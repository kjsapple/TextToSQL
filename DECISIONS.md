# Architecture & Engineering Decisions


**ADR-001: Separate `admin` and `sql_reader` roles in PostgreSQL**
- *Decision:* Run all LLM-generated queries through a dedicated `sql_reader` role granted only `SELECT` privileges, while reserving `admin` for migrations and vector indexing.
- *Why:* Prompt instructions ("only generate SELECT") can fail under prompt injection or hallucination, and even application-level SQL parsers (`sqlglot`) can have edge-case bypasses. Enforcing read-only access at the database engine layer provides true defense-in-depth—PostgreSQL itself blocks any `DELETE`, `UPDATE`, or `DROP` before data is modified.
- *Trade-off:* Requires managing two database connection strings (`ADMIN_DATABASE_URL` for indexing, `DATABASE_URL` for query execution) and adding role-grant setup in `db/init.sql`.


**ADR-002: Flat Pydantic JSON schema over regex-parsing raw LLM text**
- *Decision:* Enforce a flat `SQLDecision` Pydantic schema via the API's `response_json_schema` instead of prompting for marker prefixes (e.g., `"CLARIFY:"` / `"SQL:"`) and parsing with regex.
- *Why:* String/regex parsing is brittle—LLMs routinely wrap SQL in markdown fences, add polite preambles, or emit both a question and a guessed query at once. Structured outputs use constrained decoding on the model side, guaranteeing valid, typed fields (`action`, `ambiguity_type`, `clarification_question`, `sql`) that route deterministically in code. Keeping the schema flat (nullable fields instead of nested unions) reduces decoding overhead and prevents schema-compilation issues across providers.
- *Trade-off:* Slightly less free-form reasoning space unless an explicit `reasoning` field is added later.


***ADR-003: Bounded retry with model fallback chain for transient LLM failures**
- *Decision:* Wrap `generate_content` with a 2-attempt backoff per model across an ordered fallback chain (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite`).
- *Why:* Encountered live `503 UNAVAILABLE` spikes during Milestone 1 testing. Unbounded retries on a single endpoint stall user latency and exhaust free-tier quotas, while failing immediately breaks the pipeline. Failing over to a lighter, higher-throughput model preserves availability without changing the downstream Pydantic contract.
- *Trade-off:* Fallback models (`flash-lite`) may have slightly lower accuracy on deeply nested SQL joins compared to the primary model, so the serving model is logged for evaluation traceability.


**ADR-004: Isolated `rag_meta` schema with 768-dim L2-normalized `gemini-embedding-001` and 1-hop FK expansion**
- *Decision:* Store schema and few-shot embeddings in a dedicated `rag_meta` schema using 768-dim L2-normalized `gemini-embedding-001` vectors (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), and expand top-k table retrieval by 1-hop foreign keys.
- *Why:* Isolating `rag_meta` prevents `sql_reader` from reading internal metadata and stops dynamic schema introspection from indexing vector tables. Truncating from 3072 to 768 dims keeps vectors within `pgvector`'s 2000-dim HNSW limit while preserving retrieval quality via Matryoshka Representation Learning (with explicit L2 normalization required for non-3072 dimensions). 1-hop FK expansion prevents broken joins when a bridge table (`order_items`) does not surface in pure semantic top-k.
- *Trade-off:* 1-hop expansion adds slightly more schema tokens to the prompt on densely connected graphs.


**ADR-005: Deterministic `sqlglot` AST guardrail + statement timeout ahead of PostgreSQL execution**
- *Decision:* Parse LLM-generated SQL with `sqlglot` (`dialect="postgres"`) to enforce single-statement read-only ASTs, reject write nodes even inside CTEs, block `rag_meta` access, inject `LIMIT 100`, and apply a 5-second `statement_timeout`.
- *Why:* Catches unsafe or unbounded queries deterministically before hitting Postgres, complementing the `sql_reader` DB role with fast failure feedback and protecting against runaway cross-joins.
- *Trade-off:* Legitimate analytical queries exceeding 100 rows must specify an explicit `LIMIT`.


## ADR-006: Bounded LangGraph state machine with `interrupt()` HITL and error self-correction
- *Decision:* Orchestrate RAG retrieval, ambiguity detection, SQL execution, and answer synthesis in a 6-node LangGraph `StateGraph` using `MemorySaver` + `interrupt()` for clarification, capped at 2 clarification turns and 3 SQL repair retries.
- *Why:* Native `interrupt()` pauses graph execution cleanly without ad-hoc loop state or re-running RAG retrieval on every clarification turn, and works identically across CLI, automated evaluation harnesses, and Streamlit. Hard loop caps guarantee deterministic termination and bounded API cost even on adversarial or underspecified inputs.
- *Trade-off:* `MemorySaver` stores checkpoints in process RAM; multi-worker production deployment would swap it for `PostgresSaver` backed by the existing Postgres instance.


## ADR-007: Execution Accuracy (EX) and Clarification Trigger Rate over SQL string matching
- **Decision:* Evaluate the pipeline on a 25-query benchmark comparing a naive full-schema baseline against the full RAG + Clarification pipeline using Execution Accuracy (normalized database result-set comparison), Clarification Trigger Rate, and False Clarification Rate.
- *Why:* Equivalent SQL queries can differ in aliases, CTE structure, or join ordering, making exact string match misleading. Execution Accuracy verifies whether the user actually receives the right business data, while measuring Clarification Trigger Rate vs. False Clarification Rate ensures the engine catches real ambiguity without annoying users on clear prompts.
- *Trade-off:* Automated evaluation uses scripted user replies for ambiguous prompts, which is deterministic and reproducible but does not capture messy multi-turn human phrasing.


## ADR-008: Fail-fast HTTP timeouts and circuit-breaker failover for API contention
- *Decision:* Enforce a 15-second HTTP timeout (`HttpOptions`), route lightweight answer synthesis directly to `gemini-3.5-flash-lite`, and add a 120-second in-memory circuit breaker that skips models returning `503`/`429` instead of sleeping and retrying on every LangGraph node.
- *Why:* Observed repeated `503 UNAVAILABLE` traffic spikes and `429` free-tier rate limits during testing. Stateless retry loops compounded delays across multiple nodes (`generate` -> `clarify` -> `synthesize`) into 1–2 minute waits per query. Failing over immediately and cooling down congested models keeps latency predictable.
- *Trade-off:* If every model in the Gemini chain hits quota simultaneously, requests still fail; adding a second provider (e.g., Groq free tier) as a final fallback would further harden availability.