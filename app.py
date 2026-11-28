from pathlib import Path
import sys
import uuid

from langgraph.types import Command
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from graph import build_graph, make_initial_state

st.set_page_config(page_title="Text-to-SQL RAG + Clarification", layout="wide")


@st.cache_resource
def get_agent():
    return build_graph()


def reset_chat():
    st.session_state.messages = []
    st.session_state.pending_thread_id = None


if "messages" not in st.session_state:
    reset_chat()

st.title("Text-to-SQL RAG with Clarification Engine")
st.caption("PostgreSQL + pgvector FK-aware RAG | LangGraph HITL Interrupts | sqlglot Read-Only Guardrails")

with st.sidebar:
    st.subheader("Quick Demo Prompts")
    sample_prompts = [
        "How many customers signed up in October 2026?",
        "Show me October 2026's best customer.",
        "What are the total sales for electronics?",
        "List the order IDs from October 2026.",
        "Who won the cricket match yesterday?",
    ]
    for prompt_text in sample_prompts:
        if st.button(prompt_text, width="stretch"):
            st.session_state.queued_prompt = prompt_text

    st.divider()
    st.markdown(
        "**Active Tables:** `customers`, `products`, `orders`, `order_items`, `payments`\n\n"
        "**Guardrails:** `sql_reader` DB role + `sqlglot` AST check + `LIMIT 100` + 5s timeout"
    )
    if st.button("Clear Chat", type="secondary", width="stretch"):
        reset_chat()
        st.rerun()

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("is_clarification"):
            st.info(f"**Clarification needed ({msg['ambiguity_type']}):** {msg['content']}")
        else:
            st.markdown(msg["content"])

        meta = msg.get("meta")
        if meta:
            with st.expander("Under the Hood (RAG, SQL & Execution)"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Tables Retrieved", len(meta["retrieved_tables"]))
                c2.metric("Clarifications", meta["clarification_count"])
                c3.metric("SQL Retries", meta["retry_count"])
                c4.metric("DB Latency", f"{meta['elapsed_ms']} ms")

                st.write("**Retrieved Tables (1-hop FK expanded):**", ", ".join(meta["retrieved_tables"]))
                if meta.get("validated_sql"):
                    st.code(meta["validated_sql"], language="sql")
                if meta.get("columns") and meta.get("rows") is not None:
                    df = pd.DataFrame(meta["rows"], columns=meta["columns"])
                    st.dataframe(df, width="stretch", hide_index=True)

# Handle chat input or sidebar button click
input_placeholder = (
    "Reply to clarify your question..."
    if st.session_state.pending_thread_id
    else "Ask a question about customers, orders, products, or payments..."
)
user_input = st.chat_input(input_placeholder)
if not user_input and st.session_state.get("queued_prompt"):
    user_input = st.session_state.pop("queued_prompt")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    app = get_agent()

    with st.spinner("Running RAG retrieval and SQL router..."):
        if st.session_state.pending_thread_id:
            config = {"configurable": {"thread_id": st.session_state.pending_thread_id}}
            result = app.invoke(Command(resume=user_input), config=config)
        else:
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            result = app.invoke(make_initial_state(user_input), config=config)
            if result.get("__interrupt__"):
                st.session_state.pending_thread_id = thread_id

    if result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": payload["question"],
                "is_clarification": True,
                "ambiguity_type": payload["ambiguity_type"],
            }
        )
    else:
        st.session_state.pending_thread_id = None
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["final_answer"],
                "meta": {
                    "retrieved_tables": result["retrieved_tables"],
                    "clarification_count": result["clarification_count"],
                    "retry_count": result["retry_count"],
                    "elapsed_ms": result["elapsed_ms"],
                    "validated_sql": result.get("validated_sql"),
                    "columns": result.get("columns"),
                    "rows": result.get("rows"),
                },
            }
        )
    st.rerun()