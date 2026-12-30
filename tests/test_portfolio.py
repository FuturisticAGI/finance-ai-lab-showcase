import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from finance_ai_lab.data import DOCUMENTS, GOLDEN, EXTRACTION
from finance_ai_lab.prompt_lab import make_prompt, parse_reply, evaluate_strategy, STRATEGIES
from finance_ai_lab.retrieval import HashEmbedder, MemoryIndex, chunk_documents, cosine
from finance_ai_lab.grounded_qa import Answer, Claim, answer_question, supported, evaluate, ragas_records
from finance_ai_lab.crew import run_crew, single_pass, initial_state, reviewer, route, build_langgraph
from finance_ai_lab.integrations import QdrantIndex

class PromptTests(unittest.TestCase):
    def test_all_strategies_generate_schema(self):
        for strategy in STRATEGIES:
            self.assertIn("fee_bps", make_prompt(EXTRACTION[0][0], strategy))
        self.assertEqual(len({make_prompt("record", s) for s in STRATEGIES}), 4)

    def test_unknown_strategy(self):
        with self.assertRaises(ValueError):
            make_prompt("record", "unknown")

    def test_offline_golden_records(self):
        for s in STRATEGIES:
            row = evaluate_strategy(s)
            self.assertEqual(row["examples"], 8)
            self.assertEqual(row["exact_record_rate"], 1.0)
            self.assertEqual(row["parse_rate"], 1.0)

    def test_zero_not_missing(self):
        self.assertEqual(parse_reply('{"fund":"A","nav_usdm":0,"fee_bps":0}')["fee_bps"], 0)

    def test_rejects_bad_json_schema_and_types(self):
        bad = [
            "not json", "[]", '{"fund":"A","nav_usdm":true,"fee_bps":10}',
            '{"fund":"A","nav_usdm":10,"fee_bps":12.5}',
            '{"fund":"A","nav_usdm":NaN,"fee_bps":10}',
            '{"fund":"A","nav_usdm":-1,"fee_bps":10}',
            '{"fund":"A","nav_usdm":10,"fee_bps":0,"extra":1}',
            '{"fund":"A","nav_usdm":10}',
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_reply(raw)

    def test_bad_provider_yields_zero(self):
        result = evaluate_strategy("zero_shot", lambda text, s: "invalid")
        self.assertEqual(result["parse_rate"], 0)
        self.assertEqual(result["field_accuracy"], 0)

class RetrievalTests(unittest.TestCase):
    def test_chunk_lineage_unique(self):
        chunks = chunk_documents()
        sources = {d.id:d.text for d in DOCUMENTS}
        self.assertEqual(len(chunks), 12)
        self.assertEqual(len({c.id for c in chunks}), len(chunks))
        for c in chunks:
            self.assertIn(c.text, sources[c.source])

    def test_embedding_stable_normalized(self):
        e = HashEmbedder()
        a = e.embed("NAV reconciliation")
        self.assertEqual(a,e.embed("NAV reconciliation"))
        self.assertAlmostEqual(math.sqrt(sum(x*x for x in a)),1)

    def test_empty_embedding(self):
        self.assertEqual(sum(HashEmbedder().embed("the a")), 0)

    def test_cosine_dimension_guard(self):
        with self.assertRaises(ValueError):
            cosine([1], [1, 2])

    def test_index_top_source_and_order(self):
        hits = MemoryIndex().search(GOLDEN[0].question, 3)
        self.assertEqual(hits[0].chunk.source, "nav")
        self.assertEqual([h.score for h in hits], sorted((h.score for h in hits), reverse=True))

    def test_empty_index(self):
        self.assertEqual(MemoryIndex([]).search("NAV"), [])

    def test_k_guard(self):
        with self.assertRaises(ValueError):
            MemoryIndex().search("NAV",0)

class GroundingTests(unittest.TestCase):
    def test_literal_citation_valid(self):
        answer,hits = answer_question(GOLDEN[0].question)
        self.assertFalse(answer.abstained)
        self.assertTrue(supported(answer,hits))

    def test_fake_citation_and_modified_claim_rejected(self):
        answer,hits=answer_question(GOLDEN[0].question)
        valid=answer.claims[0]
        self.assertFalse(supported(Answer((Claim(valid.text,"invented:1"),),False,"test"),hits))
        self.assertFalse(supported(Answer((Claim("The threshold is 500 bps.",valid.citation),),False,"test"),hits))

    def test_unsupported_abstains(self):
        for q in GOLDEN:
            if q.expected_source is None:
                self.assertTrue(answer_question(q.question)[0].abstained)

    def test_empty_index_abstains(self):
        self.assertTrue(answer_question("NAV",MemoryIndex([]))[0].abstained)

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            answer_question("NAV",threshold=1.1)

    def test_goldens_and_report(self):
        metrics,rows=evaluate()
        self.assertEqual(metrics["questions"],9)
        self.assertEqual(metrics["answer_phrase_coverage"],1.0)
        self.assertEqual(metrics["abstention_accuracy"],1.0)
        self.assertEqual(metrics["retrieval_hit_rate_at_3"],1.0)
        self.assertEqual(metrics["exact_source_support_rate"],1.0)
        self.assertEqual(metrics["false_abstention_count"],0)
        records=ragas_records(rows)
        self.assertEqual(len(records),9)
        self.assertEqual(set(records[0]),{"user_input","retrieved_contexts","response","reference"})

class CrewTests(unittest.TestCase):
    def test_simple_crew_and_baseline(self):
        crew=run_crew(["nav","fees"])
        single=single_pass(["nav","fees"])
        self.assertTrue(crew["approved"] and single["approved"])
        self.assertEqual(crew["evidence"],single["evidence"])
        self.assertGreater(len(crew["calls"]),len(single["calls"]))

    def test_revision_recovers_injected_omission(self):
        state=run_crew(["nav","fees"],simulate_omission=True)
        self.assertTrue(state["approved"])
        self.assertEqual(state["attempts"],2)
        self.assertEqual(state["calls"],["planner","worker","reviewer","worker","reviewer"])

    def test_guard_stops_unknown_topic(self):
        for maximum in (1,2,5):
            state=run_crew(["nav","unknown"],max_attempts=maximum)
            self.assertFalse(state["approved"])
            self.assertEqual(state["attempts"],maximum)
            self.assertEqual(state["missing"],["unknown"])
            self.assertEqual(route(state),"finish")

    def test_review_rejects_cross_topic_citation(self):
        state=initial_state(["fees"])
        state["plan"]=["fees"]
        state["evidence"]={"fees":{"citation":"nav:1","text":MemoryIndex().chunks[0].text}}
        self.assertFalse(reviewer(state)["approved"])

    def test_invalid_attempt_limit(self):
        for limit in (0,11):
            with self.assertRaises(ValueError):
                initial_state(["nav"],limit)

    def test_deduplication_and_nonempty(self):
        self.assertEqual(initial_state([" Fees ","fees"])["requested"],["fees"])
        with self.assertRaises(ValueError):
            initial_state([" "])

class EndToEndTests(unittest.TestCase):
    def test_cli_writes_report_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            report=Path(folder)/"report.json"
            export=Path(folder)/"records.jsonl"
            subprocess.run([sys.executable,"-m","finance_ai_lab","--report",str(report),"--ragas-export",str(export)],check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(report.read_text())["grounded_qa"]["metrics"]["questions"],9)
            self.assertEqual(len(export.read_text().splitlines()),9)

class OptionalIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("qdrant_client"), "optional qdrant-client not installed")
    def test_embedded_qdrant(self):
        index=QdrantIndex()
        self.assertEqual(index.search(GOLDEN[0].question)[0].chunk.source, "nav")
        metrics,_=evaluate(index)
        self.assertEqual(metrics["retrieval_hit_rate_at_3"],1.0)

    @unittest.skipUnless(importlib.util.find_spec("langgraph"), "optional langgraph not installed")
    def test_real_langgraph_graph(self):
        graph=build_langgraph()
        for topics, omission in [(["nav","fees"],True),(["nav","unknown"],False)]:
            state=graph.invoke(initial_state(topics,simulate_omission=omission))
            baseline=run_crew(topics,simulate_omission=omission)
            self.assertEqual(state["approved"],baseline["approved"])
            self.assertEqual(state["evidence"],baseline["evidence"])
            self.assertEqual(state["calls"],baseline["calls"])

if __name__ == "__main__":
    unittest.main()
