from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
import sys
import time
import uuid

from langgraph.types import Command
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from clarifier import _call_with_fallback
from executor import execute_safe_sql
from graph import build_graph, make_initial_state

RAW_NAIVE_SCHEMA = """
customers(customer_id, full_name, city, segment, signup_date)
products(product_id, product_name, category, unit_price)
orders(order_id, customer_id, order_date, shipped_date, status)
order_items(item_id, order_id, product_id, quantity, unit_price)
payments(payment_id, order_id, payment_method, amount_paid, payment_status)
"""


class NaiveSQL(BaseModel):
    sql: str = Field(description="A single PostgreSQL SELECT query.")


def normalize_cell(val):
    if val is None:
        return None
    if isinstance(val, Decimal):
        return round(float(val), 2)
    if isinstance(val, float):
        return round(val, 2)
    if isinstance(val, int):
        return round(float(val), 2)
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    return str(val).strip().lower()


def rows_match(pred_rows: list | None, gt_rows: list | None) -> bool:
    """Execution Accuracy check: handles column aliases and extra informative columns."""
    if pred_rows is None or gt_rows is None:
        return False
    if len(pred_rows) != len(gt_rows):
        return False

    norm_pred = [tuple(normalize_cell(c) for c in r) for r in pred_rows]
    norm_gt = [tuple(normalize_cell(c) for c in r) for r in gt_rows]

    # Exact multiset match
    if sorted(norm_pred, key=str) == sorted(norm_gt, key=str):
        return True

    # Subset match: every ground-truth row's values exist inside a distinct predicted row
    remaining = list(norm_pred)
    for gt_row in norm_gt:
        matched_idx = None
        for idx, p_row in enumerate(remaining):
            if all(val in p_row for val in gt_row):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        remaining.pop(matched_idx)
    return True


def run_naive_baseline(question: str) -> dict:
    prompt = f"Schema:\n{RAW_NAIVE_SCHEMA}\n\nWrite a PostgreSQL SELECT query for:\n{question}"
    try:
        raw = _call_with_fallback(
            contents=prompt,
            system_instruction="You translate English questions into a single PostgreSQL SELECT query.",
            response_schema=NaiveSQL.model_json_schema(),
        )
        sql = NaiveSQL.model_validate_json(raw).sql
    except Exception as exc:
        return {"sql": None, "ok": False, "rows": None, "error": str(exc)}

    res = execute_safe_sql(sql)
    return {
        "sql": res.validated_sql or sql,
        "ok": res.ok,
        "rows": res.rows,
        "error": res.error,
    }


def run_full_pipeline(app, item: dict) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke(
        make_initial_state(item["question"], skip_synthesis=True),
        config=config,
    )

    clarified = False
    clarification_prompt = None
    while result.get("__interrupt__"):
        clarified = True
        payload = result["__interrupt__"][0].value
        clarification_prompt = payload["question"]
        reply = item.get(
            "simulated_clarification",
            "Use the most standard definition and order_date.",
        )
        time.sleep(3.5)
        result = app.invoke(Command(resume=reply), config=config)

    return {
        "action": result["action"],
        "clarified": clarified,
        "clarification_prompt": clarification_prompt,
        "clarification_count": result["clarification_count"],
        "retry_count": result["retry_count"],
        "retrieved_tables": result["retrieved_tables"],
        "sql": result.get("validated_sql") or result.get("sql"),
        "rows": result.get("rows"),
        "error": result.get("sql_error"),
    }


def _compute_summary(records: list[dict]) -> dict:
    clear = [r for r in records if r["category"].startswith("clear")]
    ambig = [r for r in records if r["category"] == "ambiguous"]
    oos = [r for r in records if r["category"] == "out_of_scope"]

    sql_records = clear + ambig
    n_sql = len(sql_records) or 1
    n_clear = len(clear) or 1
    n_ambig = len(ambig) or 1
    n_oos = len(oos) or 1

    overall_base = sum(r["baseline_pass"] for r in sql_records)
    overall_pipe = sum(r["pipeline_pass"] for r in sql_records)
    clear_base = sum(r["baseline_pass"] for r in clear)
    clear_pipe = sum(r["pipeline_pass"] for r in clear)
    clear_false_clarify = sum(r["clarified"] for r in clear)
    ambig_base = sum(r["baseline_pass"] for r in ambig)
    ambig_pipe = sum(r["pipeline_pass"] for r in ambig)
    ambig_clarify = sum(r["clarified"] for r in ambig)
    oos_ok = sum(r["pipeline_pass"] for r in oos)
    total_retries = sum(r["retries"] for r in records)

    return {
        "completed_queries": f"{len(records)}/25",
        "overall_sql_ex_baseline": f"{overall_base}/{len(sql_records)} ({overall_base / n_sql:.1%})",
        "overall_sql_ex_pipeline": f"{overall_pipe}/{len(sql_records)} ({overall_pipe / n_sql:.1%})",
        "clear_ex_baseline": f"{clear_base}/{len(clear)} ({clear_base / n_clear:.1%})",
        "clear_ex_pipeline": f"{clear_pipe}/{len(clear)} ({clear_pipe / n_clear:.1%})",
        "ambiguous_ex_baseline": f"{ambig_base}/{len(ambig)} ({ambig_base / n_ambig:.1%})",
        "ambiguous_ex_pipeline": f"{ambig_pipe}/{len(ambig)} ({ambig_pipe / n_ambig:.1%})",
        "clarification_trigger_rate": f"{ambig_clarify}/{len(ambig)} ({ambig_clarify / n_ambig:.1%})",
        "false_clarification_rate": f"{clear_false_clarify}/{len(clear)} ({clear_false_clarify / n_clear:.1%})",
        "out_of_scope_rejection": f"{oos_ok}/{len(oos)} ({oos_ok / n_oos:.1%})",
        "total_sql_self_corrections": total_retries,
    }


def main() -> None:
    benchmark = json.loads((ROOT / "eval" / "benchmark.json").read_text(encoding="utf-8"))
    out_path = ROOT / "eval" / "results.json"

    # Resume from any previously completed queries
    records_by_id: dict[str, dict] = {}
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        for r in existing.get("records", []):
            records_by_id[r["id"]] = r
        print(f"[resuming] Loaded {len(records_by_id)} completed queries from {out_path}", flush=True)

    app = build_graph()

    for i, item in enumerate(benchmark, start=1):
        if item["id"] in records_by_id:
            print(f"[{i:02d}/{len(benchmark)}] {item['id']} -> already completed, skipping", flush=True)
            continue

        cat = item["category"]
        print(f"[{i:02d}/{len(benchmark)}] {item['id']} ({cat}): {item['question']}", flush=True)

        gt_rows = None
        if item["ground_truth_sql"]:
            gt_res = execute_safe_sql(item["ground_truth_sql"])
            assert gt_res.ok, f"Ground truth SQL failed for {item['id']}: {gt_res.error}"
            gt_rows = gt_res.rows

        base_out = run_naive_baseline(item["question"])
        time.sleep(3.5)
        pipe_out = run_full_pipeline(app, item)
        time.sleep(3.5)

        if cat.startswith("clear") or cat == "ambiguous":
            base_ok = rows_match(base_out["rows"], gt_rows)
            pipe_ok = rows_match(pipe_out["rows"], gt_rows)
        else:
            base_ok = False
            pipe_ok = pipe_out["action"] == "out_of_scope"

        print(
            f"    Baseline EX={base_ok} | Pipeline EX={pipe_ok} | Clarified={pipe_out['clarified']} | Retries={pipe_out['retry_count']}",
            flush=True,
        )

        records_by_id[item["id"]] = {
            "id": item["id"],
            "category": cat,
            "question": item["question"],
            "baseline_pass": base_ok,
            "pipeline_pass": pipe_ok,
            "clarified": pipe_out["clarified"],
            "clarification_prompt": pipe_out["clarification_prompt"],
            "retries": pipe_out["retry_count"],
            "baseline_sql": base_out["sql"],
            "pipeline_sql": pipe_out["sql"],
        }

        ordered_records = [records_by_id[b["id"]] for b in benchmark if b["id"] in records_by_id]
        summary = _compute_summary(ordered_records)
        out_path.write_text(
            json.dumps({"summary": summary, "records": ordered_records}, indent=2),
            encoding="utf-8",
        )

    ordered_records = [records_by_id[b["id"]] for b in benchmark if b["id"] in records_by_id]
    summary = _compute_summary(ordered_records)
    print("\n================ BENCHMARK SUMMARY ================")
    for k, v in summary.items():
        print(f"{k:32s}: {v}")
    print(f"\nDetailed audit log written to: {out_path}")


if __name__ == "__main__":
    main()