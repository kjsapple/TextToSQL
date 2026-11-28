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


SYSTEM_PROMPT = """You are a senior PostgreSQL analytics assistant.
Inspect the retrieved schema and decide whether the user's request can be translated unambiguously into a single PostgreSQL SELECT query.

Rules:
1. Trigger action='clarify' ONLY for real ambiguity:
   - Metric ambiguity (e.g., 'best customer' could mean total spend vs order count, or completed vs all orders).
   - Date-column collision (e.g., 'orders in October' when both order_date and shipped_date exist).
   - Unclear categorical mapping when multiple categories could match.
2. When clarifying, ask ONE crisp question listing the exact options. Do NOT guess and generate SQL at the same time.
3. If the user already answered a clarification, incorporate it and generate SQL.
4. Only ever generate read-only PostgreSQL SELECT queries.
5. Strictly converse only about SQL. Do not answer to any questions unrealted to SQL. 
"""

def decide_action(
    user_question: str,
    schema_context: str,
    clarifications: list[str] | None = None,
) -> SQLDecision:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing or empty in .env")

    client = genai.Client(api_key=api_key)

    history_block = ""
    if clarifications:
        history_block = "\nUser Clarifications So Far:\n" + "\n".join(
            f"- {c}" for c in clarifications
        )

    prompt = f"""Retrieved Database Schema:
{schema_context}

User Question: {user_question}
{history_block}
"""

    last_error = None
    for model_name in MODEL_FALLBACK_CHAIN:
        for attempt in range(2):
            try:
                print(f"[calling {model_name} (attempt {attempt + 1})...]", flush=True)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_json_schema=SQLDecision.model_json_schema(),
                        temperature=0.0,
                    ),
                )
                print(f"[served by: {model_name}]", flush=True)
                return SQLDecision.model_validate_json(response.text)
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
                    print(f"[{model_name} unavailable (404), trying next...]", flush=True)
                    break
                else:
                    raise

    raise RuntimeError(f"All models in fallback chain failed. Last error: {last_error}")


if __name__ == "__main__":
    sample_schema = """
    customers(customer_id, full_name, city, segment, signup_date)
    orders(order_id, customer_id, order_date, shipped_date, status)
    order_items(item_id, order_id, product_id, quantity, unit_price)
    """

    for q in [
        "How many customers signed up in October 2026?",
        "Show me October's best customer",
    ]:
        print(f"\nQuery: {q}", flush=True)
        decision = decide_action(q, sample_schema)
        print(decision.model_dump_json(indent=2), flush=True)