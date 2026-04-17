"""
AWS Lambda handler for ASCOE.

Triggered by S3 PutObject events on ``forecasts.csv``.

Flow:
    1. Parse S3 event → extract bucket & key.
    2. Pull inventory.csv, forecasts.csv, logistics.csv from S3.
    3. Validate data (fail-fast).
    4. Run the configured solver (Gurobi or OR-Tools).
    5. Run sensitivity analysis + shadow pricing.
    6. Write ``optimized_orders.json`` to S3.
    7. Archive run to ``s3://<bucket>/history/<timestamp>/``.
    8. Return execution summary.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import boto3

from src.config import DEFAULT_CONFIG, AppConfig, SolverBackend, SolverConfig
from src.data_loader import parse_forecasts_csv, parse_inventory_csv, parse_logistics_csv
from src.validators import validate_inputs
from src.solvers import create_solver
from src.analysis import extract_shadow_prices
from src.reporting import generate_html_report

logger = logging.getLogger("ascoe")
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

# Reusable boto3 client (warm across invocations)
_s3 = None


def _get_s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3")
    return _s3


def _read_s3_text(bucket: str, key: str) -> str:
    """Read an S3 object and return its body as UTF-8 text."""
    resp = _get_s3().get_object(Bucket=bucket, Key=key)
    return resp["Body"].read().decode("utf-8")


def _write_s3_json(bucket: str, key: str, data: dict) -> None:
    """Write a dict as JSON to S3."""
    _get_s3().put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(data, indent=2, default=str),
        ContentType="application/json",
    )


def _write_s3_html(bucket: str, key: str, html: str) -> None:
    """Write an HTML string to S3."""
    _get_s3().put_object(
        Bucket=bucket,
        Key=key,
        Body=html.encode("utf-8"),
        ContentType="text/html",
    )

def _build_output(result, shadow_report, elapsed: float) -> dict:
    """Build the optimized_orders.json payload."""
    return {
        "metadata": {
            "solver_backend": result.solver_backend,
            "status": result.status,
            "objective_value": result.objective_value,
            "solve_time_seconds": round(result.solve_time_seconds, 4),
            "total_time_seconds": round(elapsed, 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "orders": [
            {"item_id": k[0], "period": k[1], "quantity": v}
            for k, v in sorted(result.orders.items())
        ],
        "inventory_levels": [
            {"item_id": k[0], "period": k[1], "level": v}
            for k, v in sorted(result.inventory_levels.items())
        ],
        "stockouts": [
            {"item_id": k[0], "period": k[1], "quantity": v}
            for k, v in sorted(result.stockouts.items())
        ],
        "shadow_prices": {
            "binding_constraints": shadow_report.binding_constraints,
            "sample_prices": dict(
                list(shadow_report.prices.items())[:20]  # top 20 for brevity
            ),
        },
    }


# ---------------------------------------------------------------------------
# Lambda entry point
# ---------------------------------------------------------------------------

def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """
    AWS Lambda handler — triggered by S3 PutObject on forecasts.csv.

    Parameters
    ----------
    event : dict
        S3 event notification payload.
    context : LambdaContext
        AWS Lambda context object.

    Returns
    -------
    dict
        Execution summary with status code.
    """
    t0 = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    try:
        # --- 1. Parse S3 event ---
        record = event["Records"][0]["s3"]
        bucket = record["bucket"]["name"]
        trigger_key = record["object"]["key"]
        logger.info("Triggered by s3://%s/%s", bucket, trigger_key)

        # --- 2. Load config ---
        config = AppConfig(
            solver=SolverConfig(
                backend=SolverBackend(
                    os.environ.get("SOLVER_BACKEND", "gurobi")
                ),
                time_limit_seconds=float(
                    os.environ.get("SOLVER_TIME_LIMIT", "25")
                ),
                verbose=False,
            ),
        )
        data_prefix = config.aws.s3_data_prefix

        # --- 3. Pull CSVs from S3 ---
        logger.info("Loading data from s3://%s/%s*", bucket, data_prefix)
        inventory_text = _read_s3_text(bucket, f"{data_prefix}inventory.csv")
        forecasts_text = _read_s3_text(bucket, f"{data_prefix}forecasts.csv")
        logistics_text = _read_s3_text(bucket, f"{data_prefix}logistics.csv")

        inventory = parse_inventory_csv(inventory_text)
        forecasts = parse_forecasts_csv(forecasts_text)
        routes = parse_logistics_csv(logistics_text)

        # --- 4. Validate (fail-fast) ---
        validate_inputs(inventory, forecasts, routes, config.planning_horizon)

        # --- 5. Solve ---
        solver = create_solver(config.solver.backend, config=config.solver)
        result = solver.optimize(
            inventory, forecasts, routes, config.planning_horizon
        )

        if result.status not in ("OPTIMAL", "FEASIBLE"):
            raise RuntimeError(f"Solver returned status: {result.status}")

        # --- 6. Shadow prices ---
        shadow = extract_shadow_prices(result)

        # --- 7. Build output ---
        elapsed = time.perf_counter() - t0
        output = _build_output(result, shadow, elapsed)

        # --- 8. Write results to S3 ---
        results_key = f"{config.aws.s3_results_prefix}optimized_orders.json"
        _write_s3_json(bucket, results_key, output)
        logger.info("Results written to s3://%s/%s", bucket, results_key)

        # --- 9. Generate & Write HTML Report ---
        html_report = generate_html_report(result, shadow, run_id)
        report_key = f"{config.aws.s3_reports_prefix}{run_id}/index.html"
        _write_s3_html(bucket, report_key, html_report)
        logger.info("Plotly HTML report written to s3://%s/%s", bucket, report_key)

        # --- 10. Archive to history ---
        history_key = f"{config.aws.s3_history_prefix}{run_id}/optimized_orders.json"
        _write_s3_json(bucket, history_key, output)
        logger.info("Archived to s3://%s/%s", bucket, history_key)

        return {
            "statusCode": 200,
            "body": {
                "message": "Optimization completed successfully",
                "run_id": run_id,
                "status": result.status,
                "objective": result.objective_value,
                "solve_time": result.solve_time_seconds,
                "total_time": elapsed,
                "results_key": results_key,
                "report_key": report_key,
                "history_key": history_key,
            },
        }

    except Exception as e:
        elapsed = time.perf_counter() - t0
        logger.exception("Lambda execution failed after %.2fs", elapsed)
        return {
            "statusCode": 500,
            "body": {
                "message": "Optimization failed",
                "error": str(e),
                "run_id": run_id,
                "total_time": elapsed,
            },
        }
