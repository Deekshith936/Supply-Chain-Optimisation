"""
ORToolsOptimizer — concrete Strategy using Google OR-Tools.

A license-free alternative to Gurobi that uses OR-Tools' GLOP (LP)
or CP-SAT (MIP) solver.  Formulates the same multi-period, multi-item
model as GurobiOptimizer so results are directly comparable.

This solver is useful when:
- No Gurobi license is available.
- Running in CI/CD where Gurobi licensing is impractical.
- Benchmarking solver performance across engines.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence

from src.config import SolverBackend, SolverConfig
from src.models import Forecast, InventoryItem, LogisticsRoute
from src.solvers import register_solver
from src.solvers.base import AbstractSolver, SolverResult

logger = logging.getLogger(__name__)

try:
    from ortools.linear_solver import pywraplp

    _ORTOOLS_AVAILABLE = True
except ImportError:
    _ORTOOLS_AVAILABLE = False


@register_solver(SolverBackend.ORTOOLS)
class ORToolsOptimizer(AbstractSolver):
    """
    LP solver backed by Google OR-Tools (GLOP backend).

    Attributes
    ----------
    _solver : pywraplp.Solver | None
        The OR-Tools solver object, populated by ``build_model``.
    """

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        super().__init__(config)
        if not _ORTOOLS_AVAILABLE:
            raise ImportError(
                "ortools is not installed. "
                "Install it with: pip install ortools"
            )
        self._solver: Optional[pywraplp.Solver] = None
        self._items: list[str] = []
        self._periods: list[int] = []
        # Store variable references for result extraction
        self._X: dict[tuple[str, int], pywraplp.Variable] = {}
        self._I: dict[tuple[str, int], pywraplp.Variable] = {}
        self._S: dict[tuple[str, int], pywraplp.Variable] = {}
        self._F: dict[tuple[str, str, str, int], pywraplp.Variable] = {}
        self._constraints: dict[str, pywraplp.Constraint] = {}

    # ------------------------------------------------------------------
    # build_model
    # ------------------------------------------------------------------

    def build_model(
        self,
        inventory: Sequence[InventoryItem],
        forecasts: Sequence[Forecast],
        routes: Sequence[LogisticsRoute],
        planning_horizon: int,
    ) -> None:
        solver = pywraplp.Solver.CreateSolver("GLOP")
        if solver is None:
            raise RuntimeError("OR-Tools GLOP solver not available.")

        if self.config.time_limit_seconds:
            solver.SetTimeLimit(int(self.config.time_limit_seconds * 1000))

        # --- Index sets ---
        items = sorted({inv.item_id for inv in inventory})
        periods = list(range(1, planning_horizon + 1))
        self._items = items
        self._periods = periods

        # --- Data lookups ---
        storage_cost = {inv.item_id: inv.storage_cost_per_unit for inv in inventory}
        penalty_cost = {inv.item_id: inv.stockout_penalty for inv in inventory}
        initial_stock = {inv.item_id: inv.current_stock for inv in inventory}

        demand: dict[tuple[str, int], float] = {}
        for f in forecasts:
            demand[(f.item_id, f.period)] = f.expected_demand

        ship_cost: dict[tuple[str, str], float] = {}
        sources: set[str] = set()
        dests: set[str] = set()
        for r in routes:
            ship_cost[(r.source_id, r.dest_id)] = r.shipping_cost
            sources.add(r.source_id)
            dests.add(r.dest_id)

        infinity = solver.infinity()

        # --- Decision variables ---
        X: dict[tuple[str, int], pywraplp.Variable] = {}
        I: dict[tuple[str, int], pywraplp.Variable] = {}
        S: dict[tuple[str, int], pywraplp.Variable] = {}
        F: dict[tuple[str, str, str, int], pywraplp.Variable] = {}

        for i in items:
            for t in periods:
                X[i, t] = solver.NumVar(0, infinity, f"order_{i}_{t}")
                I[i, t] = solver.NumVar(0, infinity, f"inv_{i}_{t}")
                S[i, t] = solver.NumVar(0, infinity, f"stockout_{i}_{t}")

        if sources and dests:
            for s in sources:
                for d in dests:
                    for i in items:
                        for t in periods:
                            F[s, d, i, t] = solver.NumVar(
                                0, infinity, f"flow_{s}_{d}_{i}_{t}"
                            )

        # --- Objective ---
        ordering_cost = 10.0
        objective = solver.Objective()

        for i in items:
            for t in periods:
                objective.SetCoefficient(X[i, t], ordering_cost)
                objective.SetCoefficient(I[i, t], storage_cost.get(i, 0.0))
                objective.SetCoefficient(S[i, t], penalty_cost.get(i, 0.0))

        for key, var in F.items():
            s, d, _, _ = key
            objective.SetCoefficient(var, ship_cost.get((s, d), 0.0))

        objective.SetMinimization()

        # --- Constraints ---
        constraints: dict[str, pywraplp.Constraint] = {}
        for i in items:
            for t in periods:
                d_it = demand.get((i, t), 0.0)
                prev_inv = initial_stock.get(i, 0.0) if t == 1 else None

                # I[i,t] = prev_inv + X[i,t] - demand + S[i,t]
                # => I[i,t] - X[i,t] - S[i,t] + I[i,t-1]? = prev_inv - demand
                # Rearranged: I[i,t] - X[i,t] - S[i,t] = prev_inv - d_it  (t=1)
                #             I[i,t] - I[i,t-1] - X[i,t] - S[i,t] = -d_it (t>1)
                name = f"inv_balance_{i}_t{t}"
                ct = solver.Constraint(-d_it if t > 1 else (initial_stock.get(i, 0.0) - d_it),
                                       -d_it if t > 1 else (initial_stock.get(i, 0.0) - d_it),
                                       name)
                ct.SetCoefficient(I[i, t], 1.0)
                ct.SetCoefficient(X[i, t], -1.0)
                ct.SetCoefficient(S[i, t], -1.0)
                if t > 1:
                    ct.SetCoefficient(I[i, t - 1], -1.0)

                constraints[name] = ct

        # Flow conservation
        if F and dests:
            for d in dests:
                for i in items:
                    for t in periods:
                        name = f"flow_cons_{d}_{i}_t{t}"
                        ct = solver.Constraint(-infinity, 0.0, name)
                        for s in sources:
                            ct.SetCoefficient(F[s, d, i, t], 1.0)
                        ct.SetCoefficient(X[i, t], -1.0)
                        constraints[name] = ct

        self._solver = solver
        self._X = X
        self._I = I
        self._S = S
        self._F = F
        self._constraints = constraints

        logger.info(
            "OR-Tools model built: %d vars, %d constraints",
            solver.NumVariables(),
            solver.NumConstraints(),
        )

    # ------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------

    def solve(self) -> SolverResult:
        if self._solver is None:
            raise RuntimeError("Call build_model() before solve().")

        solver = self._solver
        t0 = time.perf_counter()
        raw_status = solver.Solve()
        elapsed = time.perf_counter() - t0

        status_map = {
            pywraplp.Solver.OPTIMAL: "OPTIMAL",
            pywraplp.Solver.FEASIBLE: "FEASIBLE",
            pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
            pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
            pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
        }
        status = status_map.get(raw_status, f"ORTOOLS_{raw_status}")

        result = SolverResult(
            status=status,
            solve_time_seconds=elapsed,
            solver_backend="ortools",
        )

        if raw_status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            result.objective_value = solver.Objective().Value()

            for (i, t), var in self._X.items():
                val = var.solution_value()
                if val > 1e-6:
                    result.orders[(i, t)] = round(val, 4)

            for (i, t), var in self._I.items():
                result.inventory_levels[(i, t)] = round(var.solution_value(), 4)

            for (i, t), var in self._S.items():
                val = var.solution_value()
                if val > 1e-6:
                    result.stockouts[(i, t)] = round(val, 4)

            for (s, d, i, t), var in self._F.items():
                val = var.solution_value()
                if val > 1e-6:
                    result.flows[(s, d, i, t)] = round(val, 4)

            # Dual values
            try:
                for name, ct in self._constraints.items():
                    result.dual_values[name] = ct.dual_value()
            except Exception:
                logger.debug("Dual values not available.")

        result.raw = solver
        logger.info(
            "OR-Tools solved: status=%s, obj=%.2f, time=%.3fs",
            status, result.objective_value or 0, elapsed,
        )
        return result

    # ------------------------------------------------------------------
    # export_model
    # ------------------------------------------------------------------

    def export_model(self, path: str) -> None:
        if self._solver is None:
            raise RuntimeError("Call build_model() before export_model().")
        lp_str = self._solver.ExportModelAsLpFormat(False)
        with open(path, "w") as f:
            f.write(lp_str)
        logger.info("Model exported to %s", path)
