"""
Tests for the analysis module (src/analysis.py).

Covers sensitivity analysis, shadow pricing, and constraint relaxation.
Uses OR-Tools (license-free) as the solver backend.
"""

from __future__ import annotations

import pytest

from src.config import SolverConfig
from src.models import Forecast, InventoryItem, LogisticsRoute

try:
    from ortools.linear_solver import pywraplp
    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False

pytestmark = pytest.mark.skipif(not HAS_ORTOOLS, reason="ortools not installed")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def inventory():
    return [
        InventoryItem("A", current_stock=100, storage_cost_per_unit=2.0, stockout_penalty=50.0),
        InventoryItem("B", current_stock=50, storage_cost_per_unit=1.5, stockout_penalty=40.0),
    ]


@pytest.fixture
def forecasts():
    return [
        Forecast("A", period=1, expected_demand=30, confidence_interval=5),
        Forecast("A", period=2, expected_demand=40, confidence_interval=8),
        Forecast("B", period=1, expected_demand=20, confidence_interval=3),
        Forecast("B", period=2, expected_demand=25, confidence_interval=4),
    ]


@pytest.fixture
def routes():
    return [
        LogisticsRoute("WH_1", "STORE_A", lead_time=1, shipping_cost=5.0),
    ]


@pytest.fixture
def solver():
    from src.solvers.ortools_solver import ORToolsOptimizer
    return ORToolsOptimizer(SolverConfig(verbose=False))


HORIZON = 2


# ---------------------------------------------------------------------------
# Sensitivity Analysis
# ---------------------------------------------------------------------------

class TestSensitivityAnalysis:
    def test_shipping_cost_sweep(self, solver, inventory, forecasts, routes):
        from src.analysis import run_sensitivity_analysis

        report = run_sensitivity_analysis(
            solver, inventory, forecasts, routes, HORIZON,
            parameter="shipping_cost",
            multiplier_range=(0.5, 1.5),
            steps=5,
        )
        assert report.parameter_name == "shipping_cost"
        assert len(report.breakpoints) == 5
        # Each breakpoint should have the expected keys
        for bp in report.breakpoints:
            assert "multiplier" in bp
            assert "objective" in bp
            assert "order_changed" in bp

    def test_storage_cost_sweep(self, solver, inventory, forecasts, routes):
        from src.analysis import run_sensitivity_analysis

        report = run_sensitivity_analysis(
            solver, inventory, forecasts, routes, HORIZON,
            parameter="storage_cost",
            steps=3,
        )
        assert report.parameter_name == "storage_cost"
        assert len(report.breakpoints) == 3

    def test_stockout_penalty_sweep(self, solver, inventory, forecasts, routes):
        from src.analysis import run_sensitivity_analysis

        report = run_sensitivity_analysis(
            solver, inventory, forecasts, routes, HORIZON,
            parameter="stockout_penalty",
            steps=3,
        )
        assert report.parameter_name == "stockout_penalty"
        assert len(report.breakpoints) == 3

    def test_unknown_parameter_raises(self, solver, inventory, forecasts, routes):
        from src.analysis import run_sensitivity_analysis

        with pytest.raises(ValueError, match="Unknown parameter"):
            run_sensitivity_analysis(
                solver, inventory, forecasts, routes, HORIZON,
                parameter="nonexistent_param",
            )


# ---------------------------------------------------------------------------
# Shadow Pricing
# ---------------------------------------------------------------------------

class TestShadowPricing:
    def test_extract_shadow_prices(self, solver, inventory, forecasts, routes):
        from src.analysis import extract_shadow_prices

        result = solver.optimize(inventory, forecasts, routes, HORIZON)
        report = extract_shadow_prices(result)

        assert isinstance(report.prices, dict)
        assert isinstance(report.binding_constraints, list)
        # LP should have dual values
        assert len(report.prices) > 0

    def test_shadow_price_storage(self, solver, inventory, forecasts, routes):
        from src.analysis import shadow_price_storage

        result = solver.optimize(inventory, forecasts, routes, HORIZON)
        prices = shadow_price_storage(result)

        assert isinstance(prices, dict)
        # Should have prices for items that appear in constraints
        assert len(prices) > 0

    def test_empty_dual_values(self):
        from src.analysis import extract_shadow_prices
        from src.solvers.base import SolverResult

        result = SolverResult(status="OPTIMAL", dual_values={})
        report = extract_shadow_prices(result)
        assert len(report.prices) == 0
        assert len(report.binding_constraints) == 0


# ---------------------------------------------------------------------------
# Constraint Relaxation
# ---------------------------------------------------------------------------

class TestConstraintRelaxation:
    def test_stockout_tolerance_relaxation(self, solver, inventory, forecasts, routes):
        from src.analysis import run_constraint_relaxation

        report = run_constraint_relaxation(
            solver, inventory, forecasts, routes, HORIZON,
            constraints_to_relax={"stockout_tolerance": [5, 10, 20]},
        )
        assert report.base_objective > 0
        assert "stockout_tolerance" in report.relaxation_curves
        curve = report.relaxation_curves["stockout_tolerance"]
        assert len(curve) == 3

        # Relaxation should not increase cost
        for point in curve:
            assert point.new_objective <= report.base_objective + 0.01

    def test_lead_time_reduction_relaxation(self, solver, inventory, forecasts, routes):
        from src.analysis import run_constraint_relaxation

        report = run_constraint_relaxation(
            solver, inventory, forecasts, routes, HORIZON,
            constraints_to_relax={"lead_time_reduction": [1]},
        )
        assert "lead_time_reduction" in report.relaxation_curves

    def test_default_relaxation(self, solver, inventory, forecasts, routes):
        from src.analysis import run_constraint_relaxation

        report = run_constraint_relaxation(
            solver, inventory, forecasts, routes, HORIZON,
        )
        # Default uses stockout_tolerance with 4 delta points
        assert "stockout_tolerance" in report.relaxation_curves
        assert len(report.relaxation_curves["stockout_tolerance"]) == 4

    def test_improvement_per_unit_is_positive_or_zero(self, solver, inventory, forecasts, routes):
        from src.analysis import run_constraint_relaxation

        report = run_constraint_relaxation(
            solver, inventory, forecasts, routes, HORIZON,
            constraints_to_relax={"stockout_tolerance": [10, 20]},
        )
        for point in report.relaxation_curves["stockout_tolerance"]:
            assert point.improvement_per_unit >= -0.01  # allow small numerical noise
