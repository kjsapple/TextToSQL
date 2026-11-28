import os
from dataclasses import dataclass
from dotenv import load_dotenv
from google import genai
from pgvector import Vector
from pgvector.psycopg import register_vector
import psycopg

from indexer import embed_text

load_dotenv(override=True)


@dataclass
class RetrievedContext:
    tables: list[str]
    schema_text: str
    few_shot_text: str


def retrieve_context(
    user_question: str,
    top_k_tables: int = 2,
    top_k_examples: int = 3,
    expand_fk: bool = True,
) -> RetrievedContext:
    api_key = os.environ["GEMINI_API_KEY"].strip()
    admin_url = os.environ["ADMIN_DATABASE_URL"].strip()
    client = genai.Client(api_key=api_key)

    query_vec = Vector(embed_text(client, user_question, task_type="RETRIEVAL_QUERY"))

    with psycopg.connect(admin_url) as conn:
        register_vector(conn)

        top_tables = conn.execute(
            """
            SELECT table_name, doc_text, fk_neighbors, 1 - (embedding <=> %s) AS sim
            FROM rag_meta.schema_docs
            ORDER BY embedding <=> %s
            LIMIT %s;
            """,
            (query_vec, query_vec, top_k_tables),
        ).fetchall()

        selected_names: list[str] = []
        neighbor_names: set[str] = set()
        docs_by_table: dict[str, str] = {}

        for table_name, doc_text, fk_neighbors, _ in top_tables:
            selected_names.append(table_name)
            docs_by_table[table_name] = doc_text
            if expand_fk:
                neighbor_names.update(fk_neighbors)

        extra_tables = sorted(neighbor_names - set(selected_names))
        if extra_tables:
            extra_rows = conn.execute(
                """
                SELECT table_name, doc_text
                FROM rag_meta.schema_docs
                WHERE table_name = ANY(%s);
                """,
                (extra_tables,),
            ).fetchall()
            for table_name, doc_text in extra_rows:
                selected_names.append(table_name)
                docs_by_table[table_name] = doc_text

        few_shots = conn.execute(
            """
            SELECT question, sql_query, 1 - (embedding <=> %s) AS sim
            FROM rag_meta.few_shots
            ORDER BY embedding <=> %s
            LIMIT %s;
            """,
            (query_vec, query_vec, top_k_examples),
        ).fetchall()

    schema_text = "\n\n---\n\n".join(docs_by_table[t] for t in selected_names)
    few_shot_text = "\n\n".join(
        f"Example {i + 1}:\nQuestion: {q}\nSQL: {sql}"
        for i, (q, sql, _) in enumerate(few_shots)
    )

    return RetrievedContext(
        tables=selected_names,
        schema_text=schema_text,
        few_shot_text=few_shot_text,
    )


if __name__ == "__main__":
    ctx = retrieve_context("Which customer spent the most on electronics in October?")
    print("Retrieved tables (with 1-hop FK expansion):", ctx.tables)
    print("\n--- Top Few-Shot Examples ---\n", ctx.few_shot_text)