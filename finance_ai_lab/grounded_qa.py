"""Retrieval, exact-source support validation, abstention, golden-set metrics."""
from dataclasses import dataclass
from .data import GOLDEN
from .retrieval import MemoryIndex, Retriever, Chunk, Hit

ABSTAIN = "Insufficient evidence in the synthetic policy corpus."
DEFAULT_THRESHOLD = 0.24

@dataclass(frozen=True)
class Claim:
    text: str
    citation: str

@dataclass(frozen=True)
class Answer:
    claims: tuple[Claim, ...]
    abstained: bool
    reason: str

    @property
    def text(self) -> str:
        return ABSTAIN if self.abstained else " ".join(f"{c.text} [{c.citation}]" for c in self.claims)

def supported(answer: Answer, retrieved: list[Hit]) -> bool:
    """Strict extractive support, not semantic entailment or RAGAS faithfulness."""
    allowed = {h.chunk.id: h.chunk.text for h in retrieved}
    if answer.abstained:
        return not answer.claims
    return bool(answer.claims) and all(
        c.citation in allowed and c.text == allowed[c.citation] for c in answer.claims
    )

def answer_question(question: str, index: Retriever | None = None,
                    threshold: float = DEFAULT_THRESHOLD, k: int = 3) -> tuple[Answer, list[Hit]]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    index = index or MemoryIndex()
    hits = index.search(question, k)
    if not hits or hits[0].score < threshold:
        return Answer((), True, "top_score_below_threshold"), hits
    top = hits[0]
    # Extractive baseline intentionally returns only a verified source sentence.
    reply = Answer((Claim(top.chunk.text, top.chunk.id),), False, "extractive_source")
    if not supported(reply, hits):
        return Answer((), True, "unsupported_claim"), hits
    return reply, hits

def evaluate(index: Retriever | None = None, threshold: float = DEFAULT_THRESHOLD) -> tuple[dict, list[dict]]:
    index = index or MemoryIndex()
    rows = []
    for q in GOLDEN:
        answer, hits = answer_question(q.question, index, threshold)
        expected_answer = q.expected_source is not None
        rows.append({
            "id": q.id, "question": q.question, "expected_answer": expected_answer,
            "expected_source": q.expected_source, "expected_phrase": q.expected_phrase,
            "retrieved_sources": [h.chunk.source for h in hits],
            "retrieved_contexts": [h.chunk.text for h in hits],
            "top_score": round(hits[0].score, 4) if hits else 0.0,
            "response": answer.text, "abstained": answer.abstained,
            "retrieval_hit": expected_answer and any(h.chunk.source == q.expected_source for h in hits),
            "answer_coverage": bool(expected_answer and not answer.abstained and q.expected_phrase.lower() in answer.text.lower()),
            "exact_source_support": bool(not answer.abstained and supported(answer, hits)),
        })
    answerable = [r for r in rows if r["expected_answer"]]
    unanswerable = [r for r in rows if not r["expected_answer"]]
    answered = [r for r in rows if not r["abstained"]]
    metrics = {
        "questions": len(rows), "answerable": len(answerable), "unanswerable": len(unanswerable),
        "retrieval_hit_rate_at_3": sum(r["retrieval_hit"] for r in answerable) / len(answerable),
        "answer_phrase_coverage": sum(r["answer_coverage"] for r in answerable) / len(answerable),
        "abstention_accuracy": sum(r["abstained"] for r in unanswerable) / len(unanswerable),
        "exact_source_support_rate": sum(r["exact_source_support"] for r in answered) / len(answered) if answered else None,
        "false_abstention_count": sum(r["abstained"] for r in answerable),
        "threshold": threshold,
    }
    return metrics, rows

def ragas_records(rows: list[dict]) -> list[dict]:
    """Export fields for later external evaluation; not a RAGAS score."""
    # References are minimal synthetic expected phrases (or the explicit refusal).
    return [{"user_input": r["question"], "retrieved_contexts": r["retrieved_contexts"],
             "response": r["response"], "reference": r["expected_phrase"] or ABSTAIN} for r in rows]
