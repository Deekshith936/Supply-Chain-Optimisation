"""
Tests for the fail-fast validation layer (src/validators.py).

Every individual check function is tested in isolation, plus the
aggregate ``validate_inputs`` entry point is tested for both the
happy path and multi-error aggregation.
"""

from __future__ import annotations

import pytest

from src.models import Forecast, InventoryItem, LogisticsRoute
from src.validators import ValidationError, validate_inputs


# ---------------------------------------------------------------------------
# Fixtures — reusable valid data
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_inventory() -> list[InventoryItem]:
    return [
        InventoryItem("ITEM_A", current_stock=100, storage_cost_per_unit=2.0, stockout_penalty=50.0),
        InventoryItem("ITEM_B", current_stock=200, storage_cost_per_unit=1.5, stockout_penalty=40.0),
    ]


@pytest.fixture
def valid_forecasts() -> list[Forecast]:
    return [
        Forecast("ITEM_A", period=1, expected_demand=30, confidence_interval=5),
        Forecast("ITEM_A", period=2, expected_demand=40, confidence_interval=8),
        Forecast("ITEM_B", period=1, expected_demand=20, confidence_interval=3),
        Forecast("ITEM_B", period=2, expected_demand=25, confidence_interval=4),
    ]


@pytest.fixture
def valid_routes() -> list[LogisticsRoute]:
    return [
        LogisticsRoute("WH_1", "STORE_A", lead_time=2, shipping_cost=5.0),
        LogisticsRoute("WH_1", "STORE_B", lead_time=3, shipping_cost=7.0),
    ]


PLANNING_HORIZON = 12


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

class TestHappyPath:
    def test_valid_data_passes(self, valid_inventory, valid_forecasts, valid_routes):
        """No exception should be raised for clean data."""
        validate_inputs(valid_inventory, valid_forecasts, valid_routes, PLANNING_HORIZON)


# ---------------------------------------------------------------------------
# Negative demand
# ---------------------------------------------------------------------------

class TestNegativeDemand:
    def test_single_negative_demand(self, valid_inventory, valid_routes):
        forecasts = [
            Forecast("ITEM_A", period=1, expected_demand=-10, confidence_interval=5),
        ]
        with pytest.raises(ValidationError, match="Negative demand"):
            validate_inputs(valid_inventory, forecasts, valid_routes, PLANNING_HORIZON)

    def test_zero_demand_is_valid(self, valid_inventory, valid_routes):
        forecasts = [
            Forecast("ITEM_A", period=1, expected_demand=0, confidence_interval=0),
        ]
        validate_inputs(valid_inventory, forecasts, valid_routes, PLANNING_HORIZON)


# ---------------------------------------------------------------------------
# Negative costs
# ---------------------------------------------------------------------------

class TestNegativeCosts:
    def test_negative_storage_cost(self, valid_forecasts, valid_routes):
        inventory = [
            InventoryItem("ITEM_A", current_stock=100, storage_cost_per_unit=-1.0, stockout_penalty=50.0),
        ]
        with pytest.raises(ValidationError, match="Negative cost.*Storage_Cost"):
            validate_inputs(inventory, valid_forecasts, valid_routes, PLANNING_HORIZON)

    def test_negative_stockout_penalty(self, valid_forecasts, valid_routes):
        inventory = [
            InventoryItem("ITEM_A", current_stock=100, storage_cost_per_unit=2.0, stockout_penalty=-5.0),
        ]
        with pytest.raises(ValidationError, match="Negative cost.*Stockout_Penalty"):
            validate_inputs(inventory, valid_forecasts, valid_routes, PLANNING_HORIZON)

    def test_negative_shipping_cost(self, valid_inventory, valid_forecasts):
        routes = [
            LogisticsRoute("WH_1", "STORE_A", lead_time=2, shipping_cost=-3.0),
        ]
        with pytest.raises(ValidationError, match="Negative cost.*Shipping_Cost"):
            validate_inputs(valid_inventory, valid_forecasts, routes, PLANNING_HORIZON)


# ---------------------------------------------------------------------------
# Lead-time exceeds planning horizon
# ---------------------------------------------------------------------------

class TestLeadTimeHorizon:
    def test_lead_time_equals_horizon(self, valid_inventory, valid_forecasts):
        """Lead-time == horizon means the order arrives AFTER the last period."""
        routes = [
            LogisticsRoute("WH_1", "STORE_A", lead_time=12, shipping_cost=5.0),
        ]
        with pytest.raises(ValidationError, match="Lead-time exceeds horizon"):
            validate_inputs(valid_inventory, valid_forecasts, routes, PLANNING_HORIZON)

    def test_lead_time_exceeds_horizon(self, valid_inventory, valid_forecasts):
        routes = [
            LogisticsRoute("WH_1", "STORE_A", lead_time=20, shipping_cost=5.0),
        ]
        with pytest.raises(ValidationError, match="Lead-time exceeds horizon"):
            validate_inputs(valid_inventory, valid_forecasts, routes, PLANNING_HORIZON)

    def test_lead_time_within_horizon_passes(self, valid_inventory, valid_forecasts):
        routes = [
            LogisticsRoute("WH_1", "STORE_A", lead_time=11, shipping_cost=5.0),
        ]
        validate_inputs(valid_inventory, valid_forecasts, routes, PLANNING_HORIZON)

    def test_negative_lead_time(self, valid_inventory, valid_forecasts):
        routes = [
            LogisticsRoute("WH_1", "STORE_A", lead_time=-1, shipping_cost=5.0),
        ]
        with pytest.raises(ValidationError, match="Negative lead-time"):
            validate_inputs(valid_inventory, valid_forecasts, routes, PLANNING_HORIZON)


# ---------------------------------------------------------------------------
# Orphan items
# ---------------------------------------------------------------------------

class TestOrphanItems:
    def test_forecast_references_unknown_item(self, valid_inventory, valid_routes):
        forecasts = [
            Forecast("ITEM_Z", period=1, expected_demand=10, confidence_interval=2),
        ]
        with pytest.raises(ValidationError, match="Orphan item.*ITEM_Z"):
            validate_inputs(valid_inventory, forecasts, valid_routes, PLANNING_HORIZON)


# ---------------------------------------------------------------------------
# Duplicate forecast keys
# ---------------------------------------------------------------------------

class TestDuplicateForecasts:
    def test_duplicate_item_period_pair(self, valid_inventory, valid_routes):
        forecasts = [
            Forecast("ITEM_A", period=1, expected_demand=30, confidence_interval=5),
            Forecast("ITEM_A", period=1, expected_demand=35, confidence_interval=6),
        ]
        with pytest.raises(ValidationError, match="Duplicate forecast"):
            validate_inputs(valid_inventory, forecasts, valid_routes, PLANNING_HORIZON)


# ---------------------------------------------------------------------------
# Multi-error aggregation
# ---------------------------------------------------------------------------

class TestErrorAggregation:
    def test_multiple_errors_reported_at_once(self):
        """All violations should appear in a single ValidationError."""
        inventory = [
            InventoryItem("ITEM_A", current_stock=100, storage_cost_per_unit=-1.0, stockout_penalty=-5.0),
        ]
        forecasts = [
            Forecast("ITEM_A", period=1, expected_demand=-10, confidence_interval=5),
            Forecast("ITEM_X", period=1, expected_demand=20, confidence_interval=3),
        ]
        routes = [
            LogisticsRoute("WH_1", "STORE_A", lead_time=99, shipping_cost=-2.0),
        ]
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(inventory, forecasts, routes, PLANNING_HORIZON)

        err = exc_info.value
        # Should have caught: negative demand, negative storage cost,
        # negative stockout penalty, negative shipping cost,
        # lead-time exceeds horizon, orphan ITEM_X  →  at least 6 errors
        assert len(err.errors) >= 6, f"Expected ≥6 errors, got {len(err.errors)}: {err.errors}"
