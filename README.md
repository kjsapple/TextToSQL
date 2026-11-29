# Text-to-SQL RAG with Clarification Engine

A production-oriented Text-to-SQL system built on **PostgreSQL + pgvector**, **LangGraph**, **Pydantic structured outputs**, and **`sqlglot` read-only AST guardrails**. Instead of silently guessing on ambiguous business questions (such as *"Show me October's best customer"*), the agent detects ambiguity, pauses via LangGraph `interrupt()` to ask a crisp clarifying question, and executes verified read-only SQL with automated error self-correction.

## Architecture

```mermaid
flowchart LR
    U["User Question"] --> R["Retrieve Node<br/>pgvector Schema + 1-Hop FK + Few-Shots"]
    R --> G["Generate / Router Node<br/>Pydantic SQLDecision"]
    G -->|"action = clarify (max 2 turns)"| C["Clarify Node<br/>LangGraph HITL interrupt"]
    C -->|"User Reply"| G
    G -->|"action = generate_sql"| E["Execute Node<br/>sqlglot AST + sql_reader + 5s timeout"]
    E -->|"SQL Error (max 3 retries)"| P["Repair Node<br/>Traceback Feedback"]
    P --> G
    E -->|"Success"| S["Synthesize Node<br/>Grounded Answer + Table"]
    G -->|"out_of_scope"| S
```

## Benchmark Results (25-Query Eval Suite)

Evaluated via `eval/run_eval.py` comparing a Naive Text-to-SQL baseline (raw schema, no RAG, no clarification, no repair) against the full LangGraph pipeline on PostgreSQL Execution Accuracy (EX):

| Metric | Naive Baseline | Full Pipeline (RAG + Clarify + Repair) | Delta |
|---|---:|---:|---:|
| **Overall SQL Execution Accuracy (23 queries)** | 12/23 (52.2%) | **22/23 (95.7%)** | **+43.5 pp** |
| **Clear Queries EX (15 queries)** | 11/15 (73.3%) | **15/15 (100.0%)** | **+26.7 pp** |
| **Ambiguous Queries EX (8 queries)** | 1/8 (12.5%) | **7/8 (87.5%)** | **+75.0 pp** |
| **Clarification Trigger Rate (on ambiguous)** | N/A | **8/8 (100.0%)** | — |
| **False Clarification Rate (on clear)** | N/A | **0/15 (0.0%)** | — |
| **Out-of-Scope Rejection (2 queries)** | 0/2 (0.0%) | **2/2 (100.0%)** | **+100.0 pp** |
| **SQL Self-Correction Retries Triggered** | N/A | **0** | — |

### Error Analysis (1/23 Miss: `ambig_08`)
- **Query:** *"Show me total units sold for appliances."*
- **Observed Behaviour:** The pipeline correctly clarified `'Home Appliances'` and excluded cancelled orders, but returned a per-product breakdown (`GROUP BY pr.product_name`, 2 rows) instead of a single scalar sum (1 row).
- **Root Cause (Few-Shot Granularity Anchoring):** Semantic retrieval surfaced the golden example *"Total units sold per product in Electronics & Audio"*, causing the lightweight router model to copy its `GROUP BY` clause despite no breakdown being requested.
- **Planned Mitigation:** Add an explicit granularity guardrail to `ROUTER_SYSTEM_PROMPT` (*"Do not copy `GROUP BY` clauses from few-shot examples unless the user requests a breakdown"*) and balance the few-shot store with both scalar-aggregate and grouped templates.

## Engineering Decisions

All key architectural trade-offs—including PostgreSQL role isolation (`admin` vs. `sql_reader`), isolated `rag_meta` 768-dim Matryoshka embeddings, 1-hop foreign-key expansion, `sqlglot` write-CTE blocking, and fail-fast circuit-breaker LLM failover—are documented in [`DECISIONS.md`](./DECISIONS.md).

## Quickstart

```bash
# 1. Start PostgreSQL + pgvector container (mapped to host port 5433)
docker compose up -d

# 2. Install Python dependencies
python -m pip install -r requirements.txt

# 3. Configure .env with GEMINI_API_KEY, DATABASE_URL (sql_reader), and ADMIN_DATABASE_URL (admin)

# 4. Build pgvector schema and golden few-shot embeddings
python -u src/indexer.py

# 5. Launch the interactive Streamlit demo (or run CLI via python -u src/graph.py)
streamlit run app.py

# 6. Reproduce the 25-query benchmark
python -u eval/run_eval.py
```