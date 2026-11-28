import os
import time
from dataclasses import dataclass
from dotenv import load_dotenv
import psycopg
import sqlglot
from sqlglot import exp

load_dotenv(override=True)

FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Merge,
)


@dataclass
class ExecutionResult:
    ok: bool
    validated_sql: str | None = None
    columns: list[str] | None = None
    rows: list[tuple] | None = None
    row_count: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None


def validate_and_rewrite_sql(sql: str, default_limit: int = 100) -> str:
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        raise ValueError("Empty SQL query.")

    statements = sqlglot.parse(cleaned, read="postgres")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Only a single SQL statement is allowed.")

    ast = statements[0]
    if not isinstance(ast, (exp.Select, exp.Union)):
        raise ValueError(f"Only SELECT queries are allowed (got {type(ast).__name__}).")

    for node in ast.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"Forbidden SQL operation detected: {type(node).__name__}.")
        if isinstance(node, exp.Table) and (node.db or "").lower() == "rag_meta":
            raise ValueError("Access to internal schema 'rag_meta' is forbidden.")

    if ast.args.get("limit") is None:
        ast = ast.limit(default_limit)

    return ast.sql(dialect="postgres")


def execute_safe_sql(sql: str, timeout_ms: int = 5000) -> ExecutionResult:
    try:
        safe_sql = validate_and_rewrite_sql(sql)
    except Exception as exc:
        return ExecutionResult(ok=False, error=f"ValidationError: {exc}")

    readonly_url = os.environ["DATABASE_URL"].strip()
    start = time.perf_counter()
    try:
        with psycopg.connect(readonly_url) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)};")
                cur.execute(safe_sql)
                columns = [desc.name for desc in cur.description] if cur.description else []
                rows = cur.fetchall()
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return ExecutionResult(
            ok=True,
            validated_sql=safe_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return ExecutionResult(
            ok=False,
            validated_sql=safe_sql,
            elapsed_ms=elapsed_ms,
            error=f"DatabaseError: {exc}",
        )


if __name__ == "__main__":
    tests = [
        ("Valid SELECT (auto-LIMIT)", "SELECT full_name, city FROM customers"),
        ("Blocked DELETE", "DELETE FROM customers"),
        (
            "Blocked write-CTE",
            "WITH d AS (DELETE FROM customers RETURNING *) SELECT * FROM d",
        ),
        ("Bad column (self-correction input)", "SELECT nonexistent_col FROM customers"),
    ]
    for label, query in tests:
        print(f"\n=== {label} ===")
        print(execute_safe_sql(query))