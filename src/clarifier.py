import json
import os
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv(override=True)

MODEL_FALLBACK_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]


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


def _call_with_fallback(
    contents: str,
    system_instruction: str,
    response_schema: dict | None = None,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing or empty in .env")

    client = genai.Client(api_key=api_key)
    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": 0.0,
    }
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_json_schema"] = response_schema

    last_error = None
    for model_name in MODEL_FALLBACK_CHAIN:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                if not response.text:
                    raise ValueError(f"{model_name} returned an empty response.")
                return response.text
            except (errors.ServerError, errors.ClientError) as e:
                last_error = e
                if e.code in (429, 500, 503):
                    wait_sec = 2 * (attempt + 1)
                    print(
                        f"[{model_name} returned {e.code}, retrying in {wait_sec}s...]",
                        flush=True,
                    )
                    time.sleep(wait_sec)
                elif e.code == 404:
                    break
                else:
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
    sections = [
        f"Retrieved Database Schema:\n{schema_context}",
    ]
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
    )