import json
import os
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv(override=True)

SQL_MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

FAST_MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

# Only pass thinking_level to models that explicitly support it
MODEL_THINKING_LEVEL = {
    "gemini-3.5-flash-lite": "minimal",
    "gemini-3.1-flash-lite": "minimal",
    "gemini-4-hydrogen": "low",
}

REQUEST_TIMEOUT_MS = 15_000   # 15s hard cap per request
COOLDOWN_SECONDS = 120        # Skip an overloaded model for 2 minutes

_CLIENT: genai.Client | None = None
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}


def _get_client() -> genai.Client:
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing or empty in .env")
        _CLIENT = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
    return _CLIENT


class SQLDecision(BaseModel):
    action: Literal["clarify", "generate_sql", "out_of_scope"] = Field(
        description="Choose 'clarify' if ambiguous, 'generate_sql' if clear, or 'out_of_scope' if unrelated to the database."
    )
    ambiguity_type: Literal["metric", "date_column", "categorical_value", "none"] = Field(
        description="Category of ambiguity detected, or 'none' if clear."
    )
    clarification_question: str | None = Field(
        description="One concise question with concrete options if action is 'clarify', else null."
    )
    sql: str | None = Field(
        description="Valid PostgreSQL SELECT query if action is 'generate_sql', else null."
    )


ROUTER_SYSTEM_PROMPT = """You are a senior PostgreSQL analytics assistant.
Inspect the retrieved schema, sample rows, and similar few-shot SQL examples, then decide whether the user's request can be translated unambiguously into a single PostgreSQL SELECT query.

Rules:
1. Trigger action='clarify' ONLY for real ambiguity:
   - Metric ambiguity (e.g., 'best customer' could mean total spend vs order count, or completed vs all orders).
   - Date-column collision (e.g., 'orders in October' when both order_date and shipped_date exist).
   - Unclear categorical mapping when multiple categories could match.
2. When clarifying, ask ONE crisp question listing the exact options. Do NOT guess and generate SQL at the same time.
3. If the user already answered a clarification, incorporate it and generate SQL.
4. If a previous SQL attempt failed with a PostgreSQL error, fix the query using the exact schema and error message—do NOT ask for clarification during a repair.
5. Only ever generate read-only PostgreSQL SELECT queries matching exact table and column names from the retrieved schema.
6. Strictly converse only about SQL. Do not answer to any questions unrealted to SQL.
"""

SYNTHESIS_SYSTEM_PROMPT = """You are a concise data analyst.
Given a user's question, any clarifications they provided, the SQL query that ran, and its exact result rows, write a direct, accurate 2-3 sentence answer grounded strictly in the returned data.
- Format currency values in INR (₹) when amounts or prices appear.
- If zero rows were returned, state that clearly without inventing numbers.
- Do not repeat raw SQL unless helpful.
"""


def _ordered_candidates(chain: list[str]) -> list[str]:
    now = time.monotonic()
    healthy = [m for m in chain if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now]
    cooling = [m for m in chain if m not in healthy]
    # Try healthy models first; only touch cooling ones if every model is in cooldown
    return healthy + cooling


def _call_with_fallback(
    contents: str,
    system_instruction: str,
    response_schema: dict | None = None,
    models: list[str] | None = None,
) -> str:
    client = _get_client()
    chain = models or SQL_MODEL_CHAIN
    last_error: Exception | None = None

    for model_name in _ordered_candidates(chain):
        config_kwargs: dict = {
            "system_instruction": system_instruction,
            "temperature": 0.0,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = response_schema

        thinking_level = MODEL_THINKING_LEVEL.get(model_name)
        if thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=thinking_level
            )

        start = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            if not response.text:
                raise ValueError(f"{model_name} returned an empty response.")
            elapsed_s = time.perf_counter() - start
            print(f"[llm: {model_name} in {elapsed_s:.2f}s]", flush=True)
            return response.text
        except errors.APIError as e:
            last_error = e
            if e.code in (404, 429, 500, 503, 504):
                is_daily = "PerDay" in str(e) or "per day" in str(e).lower()
                cooldown = 3600 if is_daily else 65
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + cooldown
                reason = "daily quota exhausted" if is_daily else f"returned {e.code}"
                print(
                    f"[circuit-breaker: {model_name} {reason}, cooling down {cooldown}s -> failing over]",
                    flush=True,
                )
                continue
            raise
        except Exception as e:
            if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower():
                last_error = e
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + COOLDOWN_SECONDS
                print(
                    f"[circuit-breaker: {model_name} timed out after {REQUEST_TIMEOUT_MS // 1000}s -> failing over]",
                    flush=True,
                )
                continue
            raise

    raise RuntimeError(f"All models in fallback chain failed. Last error: {last_error}")


def decide_action(
    user_question: str,
    schema_context: str,
    few_shot_context: str = "",
    clarifications: list[str] | None = None,
    failed_sql: str | None = None,
    sql_error: str | None = None,
    allow_clarify: bool = True,
) -> SQLDecision:
    sections = [f"Retrieved Database Schema:\n{schema_context}"]
    if few_shot_context:
        sections.append(f"Similar Verified SQL Examples:\n{few_shot_context}")

    sections.append(f"User Question: {user_question}")

    if clarifications:
        history = "\n".join(f"- {c}" for c in clarifications)
        sections.append(f"User Clarifications So Far:\n{history}")

    if sql_error:
        sections.append(
            f"Previous SQL Attempt Failed:\nSQL: {failed_sql}\nError: {sql_error}\n"
            "Fix the SQL query directly based on the schema and error above."
        )

    if not allow_clarify:
        sections.append(
            "IMPORTANT: Clarification limit reached. Do NOT return action='clarify'. "
            "Make the most standard business assumption and return action='generate_sql'."
        )

    raw_json = _call_with_fallback(
        contents="\n\n".join(sections),
        system_instruction=ROUTER_SYSTEM_PROMPT,
        response_schema=SQLDecision.model_json_schema(),
        models=SQL_MODEL_CHAIN,
    )
    return SQLDecision.model_validate_json(raw_json)


def synthesize_answer(
    user_question: str,
    validated_sql: str,
    columns: list[str],
    rows: list[list],
    clarifications: list[str] | None = None,
) -> str:
    preview_rows = rows[:25]
    payload = {
        "question": user_question,
        "clarifications": clarifications or [],
        "sql": validated_sql,
        "columns": columns,
        "total_rows": len(rows),
        "rows_preview": preview_rows,
    }
    return _call_with_fallback(
        contents=json.dumps(payload, indent=2),
        system_instruction=SYNTHESIS_SYSTEM_PROMPT,
        models=FAST_MODEL_CHAIN,
    )