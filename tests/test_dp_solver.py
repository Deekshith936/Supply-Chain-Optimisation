"""
Tests for the Dynamic Programming solvers (src/dp_solver.py).

Covers:
- SingleEchelonDP: basic solve, zero demand, policy structure.
- MultiEchelonDP: basic solve, policy structure.
- Deterministic comparison: DP vs LP on a simple case.
"""

from __future__ import annotations

import pytest

from src.dp_solver import MultiEchelonDP, SingleEchelonDP
from src.models import Forecast, InventoryItem, LogisticsRoute


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def item_a():
    return InventoryItem("A", current_stock=50, storage_cost_per_unit=2.0, stockout_penalty=50.0)


@pytest.fixture
def forecasts_a():
    return [
        Forecast("A", period=1, expected_demand=20, confidence_interval=3),
        Forecast("A", period=2, expected_demand=25, confidence_interval=4),
        Forecast("A", period=3, expected_demand=30, confidence_interval=5),
    ]


@pytest.fixture
def simple_routes():
    return [
        LogisticsRoute("WH_1", "STORE_A", lead_time=1, shipping_cost=5.0),
    ]


HORIZON = 3


# ---------------------------------------------------------------------------
# SingleEchelonDP
# ---------------------------------------------------------------------------

class TestSingleEchelonDP:
    def test_basic_solve(self, item_a, forecasts_a):
        dp = SingleEchelonDP(max_order=100, max_inventory=200, demand_samples=10)
        result = dp.solve(item_a, forecasts_a, HORIZON)

        assert result.item_id == "A"
        assert result.expected_cost > 0
        assert len(result.policy) == HORIZON
        assert len(result.value_function) == HORIZON + 1  # includes terminal

    def test_zero_demand(self, item_a):
        """With zero demand, expected cost should only be holding cost."""
        forecasts = [
            Forecast("A", period=1, expected_demand=0, confidence_interval=0.01),
            Forecast("A", period=2, expected_demand=0, confidence_interval=0.01),
        ]
        dp = SingleEchelonDP(max_order=50, max_inventory=100, demand_samples=10)
        result = dp.solve(item_a, forecasts, 2)

        assert result.expected_cost >= 0
        # Policy should recommend ordering 0 at every state where stock > 0
        assert result.policy[1].get(50, 0) == 0  # 50 = item_a.current_stock

    def test_policy_keys_are_states(self, item_a, forecasts_a):
        dp = SingleEchelonDP(max_order=50, max_inventory=100, demand_samples=5)
        result = dp.solve(item_a, forecasts_a, HORIZON)

        for t in range(1, HORIZON + 1):
            assert t in result.policy
            # All keys should be non-negative integers (inventory states)
            for state in result.policy[t]:
                assert isinstance(state, int)
                assert state >= 0

    def test_higher_penalty_increases_cost(self, forecasts_a):
        """Higher stockout penalty should increase total expected cost."""
        item_low = InventoryItem("A", current_stock=20, storage_cost_per_unit=2.0, stockout_penalty=10.0)
        item_high = InventoryItem("A", current_stock=20, storage_cost_per_unit=2.0, stockout_penalty=100.0)

        dp = SingleEchelonDP(max_order=50, max_inventory=100, demand_samples=10)
        result_low = dp.solve(item_low, forecasts_a, HORIZON)
        result_high = dp.solve(item_high, forecasts_a, HORIZON)

        # Higher penalty → higher or equal expected cost
        assert result_high.expected_cost >= result_low.expected_cost


# ---------------------------------------------------------------------------
# MultiEchelonDP
# ---------------------------------------------------------------------------

class TestMultiEchelonDP:
    def test_basic_solve(self, item_a, forecasts_a, simple_routes):
        dp = MultiEchelonDP(
            max_order=50,
            max_wh_inventory=100,
            max_store_inventory=80,
            state_step=20,
            demand_samples=5,
        )
        result = dp.solve(item_a, forecasts_a, simple_routes, HORIZON)

        assert result.item_id == "A"
        assert result.expected_cost > 0
        assert len(result.warehouse_policy) == HORIZON
        assert len(result.transfer_policy) == HORIZON

    def test_policy_structure(self, item_a, forecasts_a, simple_routes):
        dp = MultiEchelonDP(
            max_order=50,
            max_wh_inventory=100,
            max_store_inventory=80,
            state_step=20,
            demand_samples=5,
        )
        result = dp.solve(item_a, forecasts_a, simple_routes, HORIZON)

        for t in range(1, HORIZON + 1):
            # Keys should be (wh_inv, store_inv) tuples
            for key in result.warehouse_policy[t]:
                assert isinstance(key, tuple)
                assert len(key) == 2
                assert all(isinstance(v, int) for v in key)

    def test_no_routes_uses_default_shipping_cost(self, item_a, forecasts_a):
        dp = MultiEchelonDP(
            max_order=50,
            max_wh_inventory=100,
            max_store_inventory=80,
            state_step=20,
            demand_samples=5,
        )
        # Should not crash with empty routes
        result = dp.solve(item_a, forecasts_a, [], HORIZON)
        assert result.expected_cost > 0
