import math
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg import register_vector
import psycopg

load_dotenv(override=True)

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768

TABLE_DESCRIPTIONS = {
    "customers": "Registered buyers with city, business segment (Retail/SMB/Enterprise), and signup_date.",
    "products": "Product catalog with item name, category, and base unit_price in INR.",
    "orders": "Customer orders tracking order_date, shipped_date, and fulfillment status.",
    "order_items": "Line items linking orders to products with quantity and unit_price.",
    "payments": "Payment transactions per order with payment_method, amount_paid, and payment_status.",
}

GOLDEN_FEW_SHOTS = [
    (
        "How many customers signed up in October 2026?",
        "SELECT COUNT(*) AS new_customers FROM customers WHERE signup_date >= '2026-10-01' AND signup_date < '2026-11-01';",
    ),
    (
        "Total completed revenue by payment method",
        "SELECT payment_method, SUM(amount_paid) AS total_revenue FROM payments WHERE payment_status = 'completed' GROUP BY payment_method ORDER BY total_revenue DESC;",
    ),
    (
        "Top 3 customers by total completed spend",
        "SELECT c.full_name, SUM(p.amount_paid) AS total_spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN payments p ON o.order_id = p.order_id WHERE p.payment_status = 'completed' GROUP BY c.customer_id, c.full_name ORDER BY total_spend DESC LIMIT 3;",
    ),
    (
        "Top 3 customers by number of delivered orders",
        "SELECT c.full_name, COUNT(o.order_id) AS order_count FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'delivered' GROUP BY c.customer_id, c.full_name ORDER BY order_count DESC LIMIT 3;",
    ),
    (
        "Revenue per product category excluding cancelled orders",
        "SELECT pr.category, SUM(oi.quantity * oi.unit_price) AS category_revenue FROM products pr JOIN order_items oi ON pr.product_id = oi.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status <> 'cancelled' GROUP BY pr.category ORDER BY category_revenue DESC;",
    ),
    (
        "List all refunded payments with customer names",
        "SELECT c.full_name, o.order_id, p.amount_paid, p.payment_method FROM payments p JOIN orders o ON p.order_id = o.order_id JOIN customers c ON o.customer_id = c.customer_id WHERE p.payment_status = 'refunded';",
    ),
    (
        "Orders placed in October 2026 but shipped in November 2026",
        "SELECT order_id, customer_id, order_date, shipped_date FROM orders WHERE order_date >= '2026-10-01' AND order_date < '2026-11-01' AND shipped_date >= '2026-11-01' AND shipped_date < '2026-12-01';",
    ),
    (
        "Average order value for delivered orders",
        "SELECT ROUND(AVG(order_total), 2) AS avg_order_value FROM (SELECT oi.order_id, SUM(oi.quantity * oi.unit_price) AS order_total FROM order_items oi JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'delivered' GROUP BY oi.order_id) sub;",
    ),
    (
        "Total units sold per product in Electronics & Audio",
        "SELECT pr.product_name, SUM(oi.quantity) AS units_sold FROM products pr JOIN order_items oi ON pr.product_id = oi.product_id JOIN orders o ON oi.order_id = o.order_id WHERE pr.category = 'Electronics & Audio' AND o.status <> 'cancelled' GROUP BY pr.product_name ORDER BY units_sold DESC;",
    ),
    (
        "Orders that have not been shipped yet",
        "SELECT order_id, customer_id, order_date, status FROM orders WHERE shipped_date IS NULL;",
    ),
]


def embed_text(client: genai.Client, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIMS,
        ),
    )
    vec = res.embeddings[0].values
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def fetch_schema_docs(conn: psycopg.Connection) -> list[dict]:
    tables = [
        row[0]
        for row in conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
            ORDER BY table_name;
            """
        ).fetchall()
    ]

    # Map bidirectional 1-hop FK neighbors so joins never miss bridge tables
    fk_rows = conn.execute(
        """
        SELECT tc.table_name, kcu.column_name, ccu.table_name, ccu.column_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
          ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage AS ccu
          ON ccu.constraint_name = tc.constraint_name AND ccu.table_schema = tc.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = 'public';
        """
    ).fetchall()

    fk_neighbors: dict[str, set[str]] = {t: set() for t in tables}
    fk_lines: dict[str, list[str]] = {t: [] for t in tables}
    for src_t, src_col, dst_t, dst_col in fk_rows:
        fk_neighbors[src_t].add(dst_t)
        fk_neighbors[dst_t].add(src_t)
        fk_lines[src_t].append(f"{src_t}.{src_col} -> {dst_t}.{dst_col}")

    docs = []
    for table in tables:
        cols = conn.execute(
            """
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position;
            """,
            (table,),
        ).fetchall()

        col_str = "\n".join(
            f"  - {name} ({dtype}, nullable={nullable})" for name, dtype, nullable in cols
        )
        fk_str = "\n".join(f"  - {line}" for line in fk_lines[table]) or "  - None"

        cur = conn.execute(f"SELECT * FROM public.{table} LIMIT 3;")
        col_names = [desc.name for desc in cur.description]
        sample_rows = [dict(zip(col_names, row)) for row in cur.fetchall()]
        sample_str = "\n".join(f"  - {row}" for row in sample_rows)

        doc_text = (
            f"Table: {table}\n"
            f"Description: {TABLE_DESCRIPTIONS.get(table, '')}\n"
            f"Columns:\n{col_str}\n"
            f"Foreign Keys:\n{fk_str}\n"
            f"Sample Rows:\n{sample_str}"
        )
        docs.append(
            {
                "table_name": table,
                "doc_text": doc_text,
                "fk_neighbors": sorted(fk_neighbors[table]),
            }
        )
    return docs


def build_index() -> None:
    api_key = os.environ["GEMINI_API_KEY"].strip()
    admin_url = os.environ["ADMIN_DATABASE_URL"].strip()
    client = genai.Client(api_key=api_key)

    with psycopg.connect(admin_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)

        conn.execute("CREATE SCHEMA IF NOT EXISTS rag_meta;")
        conn.execute("DROP TABLE IF EXISTS rag_meta.schema_docs;")
        conn.execute("DROP TABLE IF EXISTS rag_meta.few_shots;")

        conn.execute(
            f"""
            CREATE TABLE rag_meta.schema_docs (
                table_name   TEXT PRIMARY KEY,
                doc_text     TEXT NOT NULL,
                fk_neighbors TEXT[] NOT NULL,
                embedding    vector({EMBED_DIMS}) NOT NULL
            );
            """
        )
        conn.execute(
            f"""
            CREATE TABLE rag_meta.few_shots (
                id        SERIAL PRIMARY KEY,
                question  TEXT UNIQUE NOT NULL,
                sql_query TEXT NOT NULL,
                embedding vector({EMBED_DIMS}) NOT NULL
            );
            """
        )

        schema_docs = fetch_schema_docs(conn)
        for doc in schema_docs:
            vec = embed_text(client, doc["doc_text"], task_type="RETRIEVAL_DOCUMENT")
            conn.execute(
                """
                INSERT INTO rag_meta.schema_docs (table_name, doc_text, fk_neighbors, embedding)
                VALUES (%s, %s, %s, %s);
                """,
                (doc["table_name"], doc["doc_text"], doc["fk_neighbors"], Vector(vec)),
            )
            print(f"[indexed schema] {doc['table_name']} (FK neighbors: {doc['fk_neighbors']})")

        for question, sql_query in GOLDEN_FEW_SHOTS:
            vec = embed_text(client, question, task_type="RETRIEVAL_DOCUMENT")
            conn.execute(
                """
                INSERT INTO rag_meta.few_shots (question, sql_query, embedding)
                VALUES (%s, %s, %s);
                """,
                (question, sql_query, Vector(vec)),
            )
        print(f"[indexed few-shots] {len(GOLDEN_FEW_SHOTS)} golden queries")
        conn.commit()


if __name__ == "__main__":
    build_index()