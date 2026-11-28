# Text-to-SQL RAG with Clarification Engine

A production-oriented Text-to-SQL system built on **PostgreSQL + pgvector**, **LangGraph**, **Pydantic structured outputs**, and **`sqlglot` read-only AST guardrails**. Instead of silently guessing on ambiguous business questions (such as *"Show me October's best customer"*), the agent detects ambiguity, pauses via LangGraph `interrupt()` to ask a crisp clarifying question, and executes verified read-only SQL with automated error self-correction.

## Architecture

```mermaid
flowchart LR
    U[User Question] --> R[Retrieve Node<br/>pgvector Schema + 1-Hop FK + Few-Shots]
    R --> G[Generate / Router Node<br/>Pydantic SQLDecision]
    G -->|action = clarify<br/>max 2 turns| C[Clarify Node<br/>LangGraph HITL interrupt]
    C -->|User Reply| G
    G -->|action = generate_sql| E[Execute Node<br/>sqlglot AST + sql_reader + 5s timeout]
    E -->|SQL Error<br/>max 3 retries| P[Repair Node<br/>Traceback Feedback]
    P --> G
    E -->|Success| S[Synthesize Node<br/>Grounded Answer + Table]
    G -->|out_of_scope| S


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