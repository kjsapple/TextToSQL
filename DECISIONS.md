# Architecture & Engineering Decisions

## ADR-001: Separate `admin` and `sql_reader` roles in PostgreSQL
- **Decision:** Run all LLM-generated queries through a dedicated `sql_reader` role granted only `SELECT` privileges, while reserving `admin` for migrations and vector indexing.
- **Why:** Prompt instructions ("only generate SELECT") can fail under prompt injection or hallucination, and even application-level SQL parsers (`sqlglot`) can have edge-case bypasses. Enforcing read-only access at the database engine layer provides true defense-in-depth—PostgreSQL itself blocks any `DELETE`, `UPDATE`, or `DROP` before data is modified.
- **Trade-off:** Requires managing two database connection strings (`ADMIN_DATABASE_URL` for indexing, `DATABASE_URL` for query execution) and adding role-grant setup in `db/init.sql`.

## ADR-002: Flat Pydantic JSON schema over regex-parsing raw LLM text
- **Decision:** Enforce a flat `SQLDecision` Pydantic schema via the API's `response_json_schema` instead of prompting for marker prefixes (e.g., `"CLARIFY:"` / `"SQL:"`) and parsing with regex.
- **Why:** String/regex parsing is brittle—LLMs routinely wrap SQL in markdown fences, add polite preambles, or emit both a question and a guessed query at once. Structured outputs use constrained decoding on the model side, guaranteeing valid, typed fields (`action`, `ambiguity_type`, `clarification_question`, `sql`) that route deterministically in code. Keeping the schema flat (nullable fields instead of nested unions) reduces decoding overhead and prevents schema-compilation issues across providers.
- **Trade-off:** Slightly less free-form reasoning space unless an explicit `reasoning` field is added later.

## ADR-003: Bounded retry with model fallback chain for transient LLM failures
- **Decision:** Wrap `generate_content` with a 2-attempt backoff per model across an ordered fallback chain (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite`).
- **Why:** Encountered live `503 UNAVAILABLE` spikes during Milestone 1 testing. Unbounded retries on a single endpoint stall user latency and exhaust free-tier quotas, while failing immediately breaks the pipeline. Failing over to a lighter, higher-throughput model preserves availability without changing the downstream Pydantic contract.
- **Trade-off:** Fallback models (`flash-lite`) may have slightly lower accuracy on deeply nested SQL joins compared to the primary model, so the serving model is logged for evaluation traceability.