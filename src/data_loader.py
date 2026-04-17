"""
Data loader for ASCOE.

Reads inventory, forecasts, and logistics CSVs from local filesystem or S3,
validates column schemas, and converts rows into typed domain models.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Optional

from src.models import Forecast, InventoryItem, LogisticsRoute

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Expected CSV schemas  (column_name -> human label for error messages)
# ---------------------------------------------------------------------------
_INVENTORY_COLUMNS = {"Item_ID", "Current_Stock", "Storage_Cost_Per_Unit", "Stockout_Penalty"}
_FORECAST_COLUMNS = {"Item_ID", "Period_T", "Expected_Demand", "Confidence_Interval"}
_LOGISTICS_COLUMNS = {"Source_ID", "Dest_ID", "Lead_Time", "Shipping_Cost"}


class SchemaError(Exception):
    """Raised when a CSV does not match the expected column schema."""


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def _validate_columns(headers: set[str], expected: set[str], filename: str) -> None:
    """Raise SchemaError if any expected columns are missing."""
    missing = expected - headers
    if missing:
        raise SchemaError(
            f"[{filename}] Missing required columns: {sorted(missing)}. "
            f"Got: {sorted(headers)}"
        )


# ---------------------------------------------------------------------------
# Local filesystem loaders
# ---------------------------------------------------------------------------

def load_inventory(path: Path | str) -> list[InventoryItem]:
    """Load inventory.csv from *path* (file path)."""
    path = Path(path)
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        _validate_columns(set(reader.fieldnames or []), _INVENTORY_COLUMNS, path.name)
        return [
            InventoryItem(
                item_id=row["Item_ID"].strip(),
                current_stock=float(row["Current_Stock"]),
                storage_cost_per_unit=float(row["Storage_Cost_Per_Unit"]),
                stockout_penalty=float(row["Stockout_Penalty"]),
            )
            for row in reader
        ]


def load_forecasts(path: Path | str) -> list[Forecast]:
    """Load forecasts.csv from *path* (file path)."""
    path = Path(path)
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        _validate_columns(set(reader.fieldnames or []), _FORECAST_COLUMNS, path.name)
        return [
            Forecast(
                item_id=row["Item_ID"].strip(),
                period=int(row["Period_T"]),
                expected_demand=float(row["Expected_Demand"]),
                confidence_interval=float(row["Confidence_Interval"]),
            )
            for row in reader
        ]


def load_logistics(path: Path | str) -> list[LogisticsRoute]:
    """Load logistics.csv from *path* (file path)."""
    path = Path(path)
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        _validate_columns(set(reader.fieldnames or []), _LOGISTICS_COLUMNS, path.name)
        return [
            LogisticsRoute(
                source_id=row["Source_ID"].strip(),
                dest_id=row["Dest_ID"].strip(),
                lead_time=int(row["Lead_Time"]),
                shipping_cost=float(row["Shipping_Cost"]),
            )
            for row in reader
        ]


# ---------------------------------------------------------------------------
# Convenience: load everything from a directory
# ---------------------------------------------------------------------------

def load_all_local(
    directory: Path | str,
    inventory_file: str = "inventory.csv",
    forecasts_file: str = "forecasts.csv",
    logistics_file: str = "logistics.csv",
) -> tuple[list[InventoryItem], list[Forecast], list[LogisticsRoute]]:
    """Load all three CSVs from a single directory."""
    d = Path(directory)
    return (
        load_inventory(d / inventory_file),
        load_forecasts(d / forecasts_file),
        load_logistics(d / logistics_file),
    )


# ---------------------------------------------------------------------------
# S3 loaders (thin wrappers — actual boto3 usage deferred to lambda_handler)
# ---------------------------------------------------------------------------

def parse_inventory_csv(text: str) -> list[InventoryItem]:
    """Parse inventory CSV content from a string (e.g. S3 body)."""
    reader = csv.DictReader(io.StringIO(text))
    _validate_columns(set(reader.fieldnames or []), _INVENTORY_COLUMNS, "inventory.csv")
    return [
        InventoryItem(
            item_id=row["Item_ID"].strip(),
            current_stock=float(row["Current_Stock"]),
            storage_cost_per_unit=float(row["Storage_Cost_Per_Unit"]),
            stockout_penalty=float(row["Stockout_Penalty"]),
        )
        for row in reader
    ]


def parse_forecasts_csv(text: str) -> list[Forecast]:
    """Parse forecasts CSV content from a string."""
    reader = csv.DictReader(io.StringIO(text))
    _validate_columns(set(reader.fieldnames or []), _FORECAST_COLUMNS, "forecasts.csv")
    return [
        Forecast(
            item_id=row["Item_ID"].strip(),
            period=int(row["Period_T"]),
            expected_demand=float(row["Expected_Demand"]),
            confidence_interval=float(row["Confidence_Interval"]),
        )
        for row in reader
    ]


def parse_logistics_csv(text: str) -> list[LogisticsRoute]:
    """Parse logistics CSV content from a string."""
    reader = csv.DictReader(io.StringIO(text))
    _validate_columns(set(reader.fieldnames or []), _LOGISTICS_COLUMNS, "logistics.csv")
    return [
        LogisticsRoute(
            source_id=row["Source_ID"].strip(),
            dest_id=row["Dest_ID"].strip(),
            lead_time=int(row["Lead_Time"]),
            shipping_cost=float(row["Shipping_Cost"]),
        )
        for row in reader
    ]
