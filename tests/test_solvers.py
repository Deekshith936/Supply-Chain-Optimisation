"""
Tests for the Strategy Pattern solver architecture.

These tests verify:
1. The abstract interface contract.
2. The factory/registry mechanism.
3. Both concrete solvers produce valid SolverResult objects.
4. Edge cases: zero demand, demand spikes, single period.

NOTE: Gurobi tests are skipped if gurobipy is not installed.
      OR-Tools tests are skipped if ortools is not installed.
"""

from __future__ import annotations

import pytest

from src.config import SolverBackend, SolverConfig
from src.models import Forecast, InventoryItem, LogisticsRoute
from src.solvers.base import AbstractSolver, SolverResult


# ---------------------------------------------------------------------------
# Detect available backends
# ---------------------------------------------------------------------------

try:
    import gurobipy
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False

try:
    from ortools.linear_solver import pywraplp
    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_inventory():
    return [
        InventoryItem("A", current_stock=100, storage_cost_per_unit=2.0, stockout_penalty=50.0),
        InventoryItem("B", current_stock=50, storage_cost_per_unit=1.5, stockout_penalty=40.0),
    ]


@pytest.fixture
def simple_forecasts():
    return [
        Forecast("A", period=1, expected_demand=30, confidence_interval=5),
        Forecast("A", period=2, expected_demand=40, confidence_interval=8),
        Forecast("B", period=1, expected_demand=20, confidence_interval=3),
        Forecast("B", period=2, expected_demand=25, confidence_interval=4),
    ]


@pytest.fixture
def simple_routes():
    return [
        LogisticsRoute("WH_1", "STORE_A", lead_time=1, shipping_cost=5.0),
    ]


HORIZON = 2


# ---------------------------------------------------------------------------
# Test: Factory / Registry
# ---------------------------------------------------------------------------

class TestFactory:
    def test_create_gurobi(self):
        if not HAS_GUROBI:
            pytest.skip("gurobipy not installed")
        from src.solvers import create_solver
        solver = create_solver(SolverBackend.GUROBI)
        assert isinstance(solver, AbstractSolver)

    def test_create_ortools(self):
        if not HAS_ORTOOLS:
            pytest.skip("ortools not installed")
        from src.solvers import create_solver
        solver = create_solver(SolverBackend.ORTOOLS)
        assert isinstance(solver, AbstractSolver)

    def test_unknown_backend_raises(self):
        from src.solvers import _REGISTRY, create_solver
        # Temporarily clear registry to test error path
        original = dict(_REGISTRY)
        _REGISTRY.clear()
        try:
            with pytest.raises(ValueError, match="Unknown solver backend"):
                create_solver(SolverBackend.GUROBI)
        finally:
            _REGISTRY.update(original)


# ---------------------------------------------------------------------------
# Test: AbstractSolver cannot be instantiated directly
# ---------------------------------------------------------------------------

class TestAbstractSolver:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            AbstractSolver()


# ---------------------------------------------------------------------------
# Test: OR-Tools solver (always available in CI)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_ORTOOLS, reason="ortools not installed")
class TestORToolsSolver:
    def _make_solver(self) -> AbstractSolver:
        from src.solvers.ortools_solver import ORToolsOptimizer
        return ORToolsOptimizer(SolverConfig(verbose=False))

    def test_basic_solve(self, simple_inventory, simple_forecasts, simple_routes):
        solver = self._make_solver()
        result = solver.optimize(
            simple_inventory, simple_forecasts, simple_routes, HORIZON
        )
        assert result.status == "OPTIMAL"
        assert result.objective_value is not None
        assert result.objective_value >= 0
        assert result.solver_backend == "ortools"

    def test_zero_demand(self, simple_inventory, simple_routes):
        """With zero demand, optimal orders should be zero."""
        forecasts = [
            Forecast("A", period=1, expected_demand=0, confidence_interval=0),
            Forecast("A", period=2, expected_demand=0, confidence_interval=0),
            Forecast("B", period=1, expected_demand=0, confidence_interval=0),
            Forecast("B", period=2, expected_demand=0, confidence_interval=0),
        ]
        solver = self._make_solver()
        result = solver.optimize(simple_inventory, forecasts, simple_routes, HORIZON)
        assert result.status == "OPTIMAL"
        # No orders needed — initial stock covers everything
        assert len(result.orders) == 0

    def test_demand_spike(self, simple_inventory, simple_routes):
        """Massive demand spike should produce stockouts (not crash)."""
        forecasts = [
            Forecast("A", period=1, expected_demand=9999, confidence_interval=0),
            Forecast("B", period=1, expected_demand=9999, confidence_interval=0),
        ]
        solver = self._make_solver()
        result = solver.optimize(simple_inventory, forecasts, simple_routes, 1)
        assert result.status == "OPTIMAL"
        assert result.objective_value is not None
        # Should have some orders or stockouts
        assert len(result.orders) > 0 or len(result.stockouts) > 0

    def test_result_has_inventory_levels(self, simple_inventory, simple_forecasts, simple_routes):
        solver = self._make_solver()
        result = solver.optimize(
            simple_inventory, simple_forecasts, simple_routes, HORIZON
        )
        assert len(result.inventory_levels) > 0

    def test_dual_values_extracted(self, simple_inventory, simple_forecasts, simple_routes):
        """GLOP should provide dual values for LP."""
        solver = self._make_solver()
        result = solver.optimize(
            simple_inventory, simple_forecasts, simple_routes, HORIZON
        )
        assert len(result.dual_values) > 0

    def test_export_model(self, simple_inventory, simple_forecasts, simple_routes, tmp_path):
        solver = self._make_solver()
        solver.build_model(
            simple_inventory, simple_forecasts, simple_routes, HORIZON
        )
        lp_path = str(tmp_path / "test_model.lp")
        solver.export_model(lp_path)
        with open(lp_path) as f:
            content = f.read()
        assert "min" in content.lower() or "minimize" in content.lower()

    def test_no_routes(self, simple_inventory, simple_forecasts):
        """Model should work even with zero logistics routes."""
        solver = self._make_solver()
        result = solver.optimize(simple_inventory, simple_forecasts, [], HORIZON)
        assert result.status == "OPTIMAL"


# ---------------------------------------------------------------------------
# Test: Gurobi solver
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_GUROBI, reason="gurobipy not installed")
class TestGurobiSolver:
    def _make_solver(self) -> AbstractSolver:
        from src.solvers.gurobi_solver import GurobiOptimizer
        return GurobiOptimizer(SolverConfig(verbose=False))

    def test_basic_solve(self, simple_inventory, simple_forecasts, simple_routes):
        solver = self._make_solver()
        result = solver.optimize(
            simple_inventory, simple_forecasts, simple_routes, HORIZON
        )
        assert result.status == "OPTIMAL"
        assert result.objective_value is not None
        assert result.objective_value >= 0
        assert result.solver_backend == "gurobi"

    def test_zero_demand(self, simple_inventory, simple_routes):
        forecasts = [
            Forecast("A", period=1, expected_demand=0, confidence_interval=0),
            Forecast("A", period=2, expected_demand=0, confidence_interval=0),
            Forecast("B", period=1, expected_demand=0, confidence_interval=0),
            Forecast("B", period=2, expected_demand=0, confidence_interval=0),
        ]
        solver = self._make_solver()
        result = solver.optimize(simple_inventory, forecasts, simple_routes, HORIZON)
        assert result.status == "OPTIMAL"
        assert len(result.orders) == 0

    def test_export_lp(self, simple_inventory, simple_forecasts, simple_routes, tmp_path):
        solver = self._make_solver()
        solver.build_model(
            simple_inventory, simple_forecasts, simple_routes, HORIZON
        )
        lp_path = str(tmp_path / "test_model.lp")
        solver.export_model(lp_path)
        with open(lp_path) as f:
            content = f.read()
        assert len(content) > 0
