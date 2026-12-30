# Four applied finance experiments

All policies, names and figures are fictional. These independently authored, AI-assisted demos extend concepts encountered in RAG and agentic-AI training. They do not reproduce graded course notebooks. They do not advise investors or automate financial decisions.

## 1. Structured extraction and prompt evaluation
**Business problem:** Turn fictional investment memorandum snippets into three typed fields, preserving missing values.

```mermaid
flowchart LR
    A[Original synthetic record] --> B[Prompt strategy]
    B --> C[Provider interface]
    C --> D[Strict JSON parser]
    D --> E[Golden reference comparison]
    E --> F[Parse, field and record accuracy]
```

- Code: [prompt_lab.py](../finance_ai_lab/prompt_lab.py)
- Golden references: [data.py](../finance_ai_lab/data.py)
- Four prompt variants exercise the evaluation interface. The default provider uses regex on fictional text. All four therefore share the same deterministic output; this is **not** an experimental comparison of paid LLM performance.
- Mini-exercise: provide a new set of synthetic snippets and an authorized model provider, compare response accuracy, parse failures and usage.
  
## 2. Document retrieval and vector indexing
**Business problem:** Identify the relevant financial control policy from a small fictional corpus.

```mermaid
flowchart LR
    A[Six fictional policies] --> B[Sentence chunks and source IDs]
    B --> C[Deterministic hashed vectors]
    C --> D[Cosine index]
    Q[Question] --> D
    D --> E[Ranked source passages]
```

- Code: [retrieval.py](../finance_ai_lab/retrieval.py)
- Embedded Qdrant: [integrations.py](../finance_ai_lab/integrations.py)
- Twelve chunks, stable citations, local vector search. Lexical hashing is an explicit baseline, not a neural semantic embedding service.

## 3. Grounded answers and evaluation
**Business problem:** Provide a source-backed response to a policy question and abstain when evidence is weak.

```mermaid
flowchart TD
    A[Question] --> B[Top-k retrieval]
    B --> C{Best score meets threshold?}
    C -->|No| D[Abstain]
    C -->|Yes| E[Extract top source sentence]
    E --> F{Exact source and citation match?}
    F -->|Yes| G[Answer with citation]
    F -->|No| D
```

- Code: [grounded_qa.py](../finance_ai_lab/grounded_qa.py)
- Golden test cases: six answerable and three intentionally out-of-domain questions.
- [Export](../reports/ragas_ready.jsonl) contains RAGAS-style fields for later evaluation. No RAGAS score is claimed.
- Citation support checks exact source text, not semantic entailment. The phrase-coverage measure only tests one expected phrase per answer; it cannot prove full factual completeness.

## 4. Bounded multi-agent review
**Business problem:** Produce a coverage-checked summary of requested finance controls, without endless retries if a topic is unknowable.

```mermaid
flowchart TD
    A[Requested topics] --> B[Planner]
    B --> C[Worker]
    C --> D[Reviewer: verify evidence and coverage]
    D --> E{Approved or limit reached?}
    E -->|No| C
    E -->|Yes| F[Return evidence and unresolved topics]
```

- Code: [crew.py](../finance_ai_lab/crew.py)
- Real LangGraph integration uses the same nodes and conditional route as the standard-library baseline.
- The single-pass comparator includes a coverage review; the normal crew adds orchestration but produces the same evidence. An explicitly injected omission shows how a revision catches incomplete coverage. Unknown topics terminate with a non-approved result.
- Neither the deterministic node count nor simulated retrieval is a real LLM token-cost benchmark.
