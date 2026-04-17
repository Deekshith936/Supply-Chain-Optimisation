"""
Tests for the data loader module (src/data_loader.py).

Covers:
- Successful loading of well-formed CSVs.
- Schema validation (missing columns).
- Edge cases: empty body, single-row CSVs.
- String-based parsers (for S3 body simulation).
"""

from __future__ import annotations

import pytest
from pathlib import Path

from src.data_loader import (
    SchemaError,
    load_all_local,
    load_forecasts,
    load_inventory,
    load_logistics,
    parse_forecasts_csv,
    parse_inventory_csv,
    parse_logistics_csv,
)
from src.models import Forecast, InventoryItem, LogisticsRoute


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# Happy path — load from local files
# ---------------------------------------------------------------------------

class TestLocalLoading:
    def test_load_inventory(self):
        items = load_inventory(DATA_DIR / "inventory.csv")
        assert len(items) > 0
        assert all(isinstance(i, InventoryItem) for i in items)

    def test_load_forecasts(self):
        forecasts = load_forecasts(DATA_DIR / "forecasts.csv")
        assert len(forecasts) > 0
        assert all(isinstance(f, Forecast) for f in forecasts)

    def test_load_logistics(self):
        routes = load_logistics(DATA_DIR / "logistics.csv")
        assert len(routes) > 0
        assert all(isinstance(r, LogisticsRoute) for r in routes)

    def test_load_all_local(self):
        inv, fc, rt = load_all_local(DATA_DIR)
        assert len(inv) > 0
        assert len(fc) > 0
        assert len(rt) > 0

    def test_inventory_values(self):
        items = load_inventory(DATA_DIR / "inventory.csv")
        item_a = next(i for i in items if i.item_id == "ITEM_A")
        assert item_a.current_stock == 100
        assert item_a.storage_cost_per_unit == 2.0
        assert item_a.stockout_penalty == 50.0


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class TestSchemaValidation:
    def test_missing_inventory_column(self, tmp_path):
        csv_file = tmp_path / "bad_inventory.csv"
        csv_file.write_text("Item_ID,Current_Stock\nA,100\n")
        with pytest.raises(SchemaError, match="Missing required columns"):
            load_inventory(csv_file)

    def test_missing_forecast_column(self, tmp_path):
        csv_file = tmp_path / "bad_forecasts.csv"
        csv_file.write_text("Item_ID,Period_T\nA,1\n")
        with pytest.raises(SchemaError, match="Missing required columns"):
            load_forecasts(csv_file)

    def test_missing_logistics_column(self, tmp_path):
        csv_file = tmp_path / "bad_logistics.csv"
        csv_file.write_text("Source_ID,Dest_ID\nWH,ST\n")
        with pytest.raises(SchemaError, match="Missing required columns"):
            load_logistics(csv_file)


# ---------------------------------------------------------------------------
# String-based parsers (S3 simulation)
# ---------------------------------------------------------------------------

class TestStringParsers:
    def test_parse_inventory_csv(self):
        text = "Item_ID,Current_Stock,Storage_Cost_Per_Unit,Stockout_Penalty\nX,50,1.5,30\n"
        items = parse_inventory_csv(text)
        assert len(items) == 1
        assert items[0].item_id == "X"
        assert items[0].current_stock == 50

    def test_parse_forecasts_csv(self):
        text = "Item_ID,Period_T,Expected_Demand,Confidence_Interval\nX,1,25,4\n"
        forecasts = parse_forecasts_csv(text)
        assert len(forecasts) == 1
        assert forecasts[0].period == 1

    def test_parse_logistics_csv(self):
        text = "Source_ID,Dest_ID,Lead_Time,Shipping_Cost\nW,S,2,5.0\n"
        routes = parse_logistics_csv(text)
        assert len(routes) == 1
        assert routes[0].lead_time == 2

    def test_parse_inventory_schema_error(self):
        text = "BadCol1,BadCol2\n1,2\n"
        with pytest.raises(SchemaError):
            parse_inventory_csv(text)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_row_inventory(self, tmp_path):
        csv_file = tmp_path / "inventory.csv"
        csv_file.write_text(
            "Item_ID,Current_Stock,Storage_Cost_Per_Unit,Stockout_Penalty\n"
            "SINGLE,10,1.0,20.0\n"
        )
        items = load_inventory(csv_file)
        assert len(items) == 1

    def test_empty_body_inventory(self, tmp_path):
        csv_file = tmp_path / "inventory.csv"
        csv_file.write_text(
            "Item_ID,Current_Stock,Storage_Cost_Per_Unit,Stockout_Penalty\n"
        )
        items = load_inventory(csv_file)
        assert len(items) == 0
