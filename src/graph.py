from datetime import date, datetime
from decimal import Decimal
from typing import Any, TypedDict
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from clarifier import decide_action, synthesize_answer
from executor import execute_safe_sql
from retriever import retrieve_context

MAX_CLARIFICATIONS = 2
MAX_RETRIES = 3


class AgentState(TypedDict):
    question: str
    clarifications: list[str]
    clarification_count: int
    retrieved_tables: list[str]
    schema_text: str
    few_shot_text: str
    action: str
    ambiguity_type: str
    clarification_question: str | None
    sql: str | None
    validated_sql: str | None
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    elapsed_ms: float
    sql_error: str | None
    retry_count: int
    final_answer: str
    skip_synthesis: bool


def _serialize_cell(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def make_initial_state(question: str, skip_synthesis: bool = False) -> AgentState:
    return {
        "question": question,
        "clarifications": [],
        "clarification_count": 0,
        "retrieved_tables": [],
        "schema_text": "",
        "few_shot_text": "",
        "action": "",
        "ambiguity_type": "none",
        "clarification_question": None,
        "sql": None,
        "validated_sql": None,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "elapsed_ms": 0.0,
        "sql_error": None,
        "retry_count": 0,
        "final_answer": "",
        "skip_synthesis": skip_synthesis,
    }


def retrieve_node(state: AgentState) -> dict:
    ctx = retrieve_context(state["question"])
    return {
        "retrieved_tables": ctx.tables,
        "schema_text": ctx.schema_text,
        "few_shot_text": ctx.few_shot_text,
    }


def generate_node(state: AgentState) -> dict:
    allow_clarify = (
        state["clarification_count"] < MAX_CLARIFICATIONS
        and state["sql_error"] is None
    )
    decision = decide_action(
        user_question=state["question"],
        schema_context=state["schema_text"],
        few_shot_context=state["few_shot_text"],
        clarifications=state["clarifications"],
        failed_sql=state["sql"],
        sql_error=state["sql_error"],
        allow_clarify=allow_clarify,
    )
    return {
        "action": decision.action,
        "ambiguity_type": decision.ambiguity_type,
        "clarification_question": decision.clarification_question,
        "sql": decision.sql,
        "sql_error": None,
    }


def clarify_node(state: AgentState) -> dict:
    # Pauses graph execution and hands the question payload back to the caller (CLI or Streamlit)
    user_reply = interrupt(
        {
            "question": state["clarification_question"],
            "ambiguity_type": state["ambiguity_type"],
        }
    )
    qa_entry = (
        f"Assistant asked: {state['clarification_question']} "
        f"| User answered: {user_reply}"
    )
    return {
        "clarifications": state["clarifications"] + [qa_entry],
        "clarification_count": state["clarification_count"] + 1,
        "clarification_question": None,
    }


def execute_node(state: AgentState) -> dict:
    res = execute_safe_sql(state["sql"] or "")
    if res.ok:
        safe_rows = [[_serialize_cell(cell) for cell in row] for row in (res.rows or [])]
        return {
            "validated_sql": res.validated_sql,
            "columns": res.columns or [],
            "rows": safe_rows,
            "row_count": res.row_count,
            "elapsed_ms": res.elapsed_ms,
            "sql_error": None,
        }
    return {
        "validated_sql": res.validated_sql,
        "elapsed_ms": res.elapsed_ms,
        "sql_error": res.error,
    }


def repair_node(state: AgentState) -> dict:
    next_retry = state["retry_count"] + 1
    print(
        f"[repair {next_retry}/{MAX_RETRIES}] Feeding error back to LLM: {state['sql_error']}",
        flush=True,
    )
    return {"retry_count": next_retry}


def synthesize_node(state: AgentState) -> dict:
    if state["action"] == "out_of_scope":
        return {
            "final_answer": (
                "That question is outside the scope of this e-commerce database. "
                "I can answer questions about customers, products, orders, order items, and payments."
            )
        }

    if state["sql_error"]:
        return {
            "final_answer": (
                f"I could not execute a valid query after {state['retry_count']} repair attempts.\n"
                f"Last error: {state['sql_error']}"
            )
        }
    
    if state.get("skip_synthesis"):
        return {"final_answer": "[skipped during eval]"}

    if state["action"] != "generate_sql":
        return {
            "final_answer": (
                "I still need more specific criteria to build this query, "
                "and the clarification limit was reached. Please rephrase with exact metrics or dates."
            )
        }

    answer = synthesize_answer(
        user_question=state["question"],
        validated_sql=state["validated_sql"] or state["sql"] or "",
        columns=state["columns"],
        rows=state["rows"],
        clarifications=state["clarifications"],
    )
    return {"final_answer": answer}


def route_after_generate(state: AgentState) -> str:
    if state["action"] == "clarify" and state["clarification_count"] < MAX_CLARIFICATIONS:
        return "clarify"
    if state["action"] == "generate_sql" and state["sql"]:
        return "execute"
    return "synthesize"


def route_after_execute(state: AgentState) -> str:
    if not state["sql_error"]:
        return "synthesize"
    if state["retry_count"] < MAX_RETRIES:
        return "repair"
    return "synthesize"


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("execute", execute_node)
    builder.add_node("repair", repair_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_conditional_edges(
        "generate",
        route_after_generate,
        {"clarify": "clarify", "execute": "execute", "synthesize": "synthesize"},
    )
    builder.add_edge("clarify", "generate")
    builder.add_conditional_edges(
        "execute",
        route_after_execute,
        {"repair": "repair", "synthesize": "synthesize"},
    )
    builder.add_edge("repair", "generate")
    builder.add_edge("synthesize", END)

    return builder.compile(checkpointer=MemorySaver())


def run_cli() -> None:
    app = build_graph()
    print("Text-to-SQL RAG + Clarification CLI (type 'exit' to quit)\n")

    while True:
        question = input("Ask DB > ").strip()
        if not question or question.lower() in {"exit", "quit"}:
            break

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = app.invoke(make_initial_state(question), config=config)

        while result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            print(f"\n[Clarify | {payload['ambiguity_type']}]: {payload['question']}")
            user_reply = input("Your clarification > ").strip()
            if user_reply.lower() in {"exit", "quit"}:
                return
            result = app.invoke(Command(resume=user_reply), config=config)

        print(f"\nTables Retrieved : {result['retrieved_tables']}")
        print(f"Clarifications   : {result['clarification_count']}")
        print(f"SQL Retries      : {result['retry_count']}")
        if result.get("validated_sql"):
            print(f"Executed SQL     : {result['validated_sql']}")
            print(f"Rows ({result['row_count']}) in {result['elapsed_ms']} ms: {result['rows']}")
        print(f"\nAnswer:\n{result['final_answer']}\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    run_cli()