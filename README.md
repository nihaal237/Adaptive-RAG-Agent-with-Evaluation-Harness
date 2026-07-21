# Adaptive RAG Agent + Evaluation Harness

A self-correcting retrieval-augmented agent built with LangGraph that routes
queries across three real data sources (SQL, vector search, web), grades its
own retrieval quality, and retries or falls back when results are
insufficient — paired with a complete evaluation harness: a labeled test
set, multi-dimensional LLM judges, a human-label calibration step, and a
Streamlit dashboard.

Built as a portfolio project to demonstrate both **agentic RAG design**
(routing, self-correction, fallback logic) and **eval rigor** (labeled test
sets, judge calibration, failure analysis) — the second half is the part
most RAG projects skip.

---

# Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Router]
    B -->|sql| C1[SQL Retriever<br/>SQLite]
    B -->|docs| C2[Doc Retriever<br/>ChromaDB]
    B -->|web| C3[Web Retriever<br/>Tavily]

    C1 --> D[Grade Relevance]
    C2 --> D
    C3 --> D

    D -->|relevant| E[Generate Answer]
    D -->|not relevant<br/>retries < max| F[Rewrite Query]

    F -->|retry 1| B2{Retry route<br/>= same source}
    F -->|retry 2, still failing| G[Fallback: switch to Web]

    B2 --> C1
    B2 --> C2
    B2 --> C3
    G --> C3

    E --> H[Answer + Trace]

    style A fill:#e1e8f0,stroke:#333
    style H fill:#d4edda,stroke:#333
    style D fill:#fff3cd,stroke:#333
    style G fill:#f8d7da,stroke:#333
```

- **Router**: classifies each query as `sql`, `docs`, or `web`
- **Retrieve**: SQLite (structured order/customer data), Chroma (vector
  search over product docs), Tavily (live web search)
- **Grade**: an LLM judges whether retrieved content actually answers the
  question; if not, the query gets rewritten and retried
- **Fallback**: after repeated grading failures, the agent escalates to web
  search rather than giving up
- **Generate**: answers strictly from retrieved content, with an explicit
  caveat when relevance was low even after retries

Built with **LangGraph** for orchestration and **Gemini 2.5** (Flash for
routing/grading, Pro for generation/judging) as the model backend.

---

## Evaluation harness

- **32 hand-labeled test cases** across `sql`, `docs`, `web`, `multi`
  (ambiguous routing stress tests), and `edge` categories, at easy/medium/
  hard difficulty
- **Three independent LLM judges** per case: routing correctness,
  faithfulness (is the answer grounded in retrieved content), and
  completeness (does it fully address the question)
- **Human-label calibration**: a held-out sample is independently
  hand-scored and compared against judge output to measure how much the
  judges can actually be trusted — not just assumed
- **Streamlit dashboard**: pass rates by category/difficulty, latency
  distribution, self-correction activity (retries/fallbacks), and a
  case-by-case inspector with full execution traces

### Calibration results (16-case hand-labeled sample)

| Dimension     | Binary agreement | Mean abs error |
|---------------|-------------------|----------------|
| Routing       | 93.8%             | 0.031          |
| Faithfulness  | 87.5%             | 0.094          |
| Completeness  | 87.5%             | 0.119          |

Calibration surfaced real issues beyond judge noise — see
[`CALIBRATION_FINDINGS.md`](./CALIBRATION_FINDINGS.txt) for the full
write-up, including a SQL-retrieval bug the faithfulness judge couldn't
catch on its own (it can only check answer-vs-retrieval consistency, not
retrieval-vs-ground-truth correctness) and a case of two independent judge
calls disagreeing with each other on identical source content.

---

## Known limitations

- **SQL retriever occasionally fails to retrieve rows that exist** — the
  LLM-generated SQL sometimes doesn't match the intended filter (e.g.
  "list all refunded orders" returning zero rows despite matching data
  existing). Surfaced during calibration, not yet fixed — see
  `CALIBRATION_FINDINGS.md`.
- **Faithfulness judge only checks answer-vs-retrieval consistency**, not
  retrieval-vs-ground-truth correctness — an answer can be internally
  faithful to a *wrong* retrieval and still score well.
- **Binary routing judge can't express ambiguity** — some inputs (e.g. a
  bare "hi") don't have a single correct route, but the judge is forced to
  score strictly 0 or 1.
- **Web search results are time-sensitive by design** — several test cases
  intentionally have no fixed `gold_answer_contains` value, since the
  correct answer changes over time (e.g. "who won the most recent Super
  Bowl").

---

## Tech stack

LangGraph · Gemini 2.5 (Flash + Pro) · ChromaDB · SQLite · Tavily Search ·
Streamlit · Plotly

---

## Project structure
