"""
Tests for the Lambda handler (src/lambda_handler.py).

Uses moto to mock S3 for full integration testing.
Flow: Upload CSVs → Trigger handler → Verify output JSON in S3.
"""

from __future__ import annotations

import json
import os

import pytest

try:
    import boto3
    from moto import mock_aws
    HAS_MOTO = True
except ImportError:
    HAS_MOTO = False

try:
    from ortools.linear_solver import pywraplp
    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False

pytestmark = pytest.mark.skipif(
    not (HAS_MOTO and HAS_ORTOOLS),
    reason="moto and/or ortools not installed",
)

BUCKET = "ascoe-test-bucket"

INVENTORY_CSV = """Item_ID,Current_Stock,Storage_Cost_Per_Unit,Stockout_Penalty
A,100,2.0,50.0
B,50,1.5,40.0
"""

FORECASTS_CSV = """Item_ID,Period_T,Expected_Demand,Confidence_Interval
A,1,30,5
A,2,40,8
B,1,20,3
B,2,25,4
"""

LOGISTICS_CSV = """Source_ID,Dest_ID,Lead_Time,Shipping_Cost
WH_1,STORE_A,1,5.0
"""


@pytest.fixture
def s3_setup():
    """Create a mocked S3 bucket and upload test CSVs."""
    with mock_aws():
        # Set env vars
        os.environ["ASCOE_S3_BUCKET"] = BUCKET
        os.environ["SOLVER_BACKEND"] = "ortools"
        os.environ["AWS_DEFAULT_REGION"] = "us-east-1"
        os.environ["AWS_ACCESS_KEY_ID"] = "testing"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"

        # Reset the cached S3 client in lambda_handler
        import src.lambda_handler as lh
        lh._s3 = None

        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        s3.put_object(Bucket=BUCKET, Key="data/inventory.csv", Body=INVENTORY_CSV)
        s3.put_object(Bucket=BUCKET, Key="data/forecasts.csv", Body=FORECASTS_CSV)
        s3.put_object(Bucket=BUCKET, Key="data/logistics.csv", Body=LOGISTICS_CSV)

        yield s3


def _make_s3_event(bucket: str = BUCKET, key: str = "data/forecasts.csv") -> dict:
    """Build a minimal S3 PutObject event."""
    return {
        "Records": [
            {
                "s3": {
                    "bucket": {"name": bucket},
                    "object": {"key": key},
                }
            }
        ]
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLambdaHandler:
    def test_successful_execution(self, s3_setup):
        from src.lambda_handler import lambda_handler

        event = _make_s3_event()
        result = lambda_handler(event, None)

        assert result["statusCode"] == 200
        body = result["body"]
        assert body["status"] in ("OPTIMAL", "FEASIBLE")
        assert body["objective"] is not None
        assert body["objective"] >= 0
        assert "results_key" in body
        assert "history_key" in body

    def test_results_written_to_s3(self, s3_setup):
        from src.lambda_handler import lambda_handler

        lambda_handler(_make_s3_event(), None)

        # Verify results file exists
        resp = s3_setup.get_object(
            Bucket=BUCKET, Key="results/optimized_orders.json"
        )
        output = json.loads(resp["Body"].read().decode("utf-8"))

        assert "metadata" in output
        assert "orders" in output
        assert "inventory_levels" in output
        assert "shadow_prices" in output
        assert output["metadata"]["status"] in ("OPTIMAL", "FEASIBLE")

    def test_history_archived(self, s3_setup):
        from src.lambda_handler import lambda_handler

        result = lambda_handler(_make_s3_event(), None)
        history_key = result["body"]["history_key"]

        resp = s3_setup.get_object(Bucket=BUCKET, Key=history_key)
        output = json.loads(resp["Body"].read().decode("utf-8"))
        assert "metadata" in output

    def test_missing_csv_returns_500(self, s3_setup):
        from src.lambda_handler import lambda_handler

        # Delete inventory.csv to simulate missing data
        s3_setup.delete_object(Bucket=BUCKET, Key="data/inventory.csv")

        result = lambda_handler(_make_s3_event(), None)
        assert result["statusCode"] == 500
        assert "error" in result["body"]

    def test_execution_time_under_29s(self, s3_setup):
        from src.lambda_handler import lambda_handler

        result = lambda_handler(_make_s3_event(), None)
        assert result["body"]["total_time"] < 29.0
