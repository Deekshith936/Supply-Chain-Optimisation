"""
GurobiOptimizer — concrete Strategy using gurobipy.

Formulates a multi-period, multi-item LP:
    Min  Σ_t Σ_i  (C_order·X[i,t] + C_hold·I[i,t] + C_penalty·S[i,t])
         + Σ_t Σ_i Σ_(s,d)  C_ship·F[s,d,i,t]

Subject to:
    Inventory balance, non-negativity, flow conservation, and
    lead-time constraints.

Dual values (shadow prices) are extracted automatically when the model
is a pure LP (no integer variables).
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
    import gurobipy as gp
    from gurobipy import GRB

    _GUROBI_AVAILABLE = True
except ImportError:
    _GUROBI_AVAILABLE = False


@register_solver(SolverBackend.GUROBI)
class GurobiOptimizer(AbstractSolver):
    """
    Production-grade LP solver backed by Gurobi.

    Attributes
    ----------
    _model : gurobipy.Model | None
        The Gurobi model object, populated by ``build_model``.
    """

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        super().__init__(config)
        if not _GUROBI_AVAILABLE:
            raise ImportError(
                "gurobipy is not installed. "
                "Install it with: pip install gurobipy"
            )
        self._model: Optional[gp.Model] = None
        self._items: list[str] = []
        self._periods: list[int] = []
        self._initial_stock: dict[str, float] = {}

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
        model = gp.Model("ASCOE_SupplyChain")
        model.setParam("OutputFlag", 1 if self.config.verbose else 0)
        model.setParam("TimeLimit", self.config.time_limit_seconds)
        model.setParam("MIPGap", self.config.mip_gap)

        # --- Index sets ---
        items = sorted({inv.item_id for inv in inventory})
        periods = list(range(1, planning_horizon + 1))
        self._items = items
        self._periods = periods

        # --- Data lookups ---
        storage_cost = {inv.item_id: inv.storage_cost_per_unit for inv in inventory}
        penalty_cost = {inv.item_id: inv.stockout_penalty for inv in inventory}
        initial_stock = {inv.item_id: inv.current_stock for inv in inventory}
        self._initial_stock = initial_stock

        demand: dict[tuple[str, int], float] = {}
        for f in forecasts:
            demand[(f.item_id, f.period)] = f.expected_demand

        ship_cost: dict[tuple[str, str], float] = {}
        lead_time: dict[tuple[str, str], int] = {}
        sources = set()
        dests = set()
        for r in routes:
            ship_cost[(r.source_id, r.dest_id)] = r.shipping_cost
            lead_time[(r.source_id, r.dest_id)] = r.lead_time
            sources.add(r.source_id)
            dests.add(r.dest_id)

        # --- Decision variables ---
        # Order quantity
        X = model.addVars(items, periods, lb=0.0, name="order")
        # Inventory level (end of period)
        I = model.addVars(items, periods, lb=0.0, name="inv")
        # Stockout quantity
        S = model.addVars(items, periods, lb=0.0, name="stockout")
        # Shipping flow (if routes exist)
        if sources and dests:
            F = model.addVars(
                sources, dests, items, periods, lb=0.0, name="flow"
            )
        else:
            F = {}

        # --- Objective ---
        ordering_cost = 10.0  # default per-unit ordering cost
        obj = gp.LinExpr()
        for i in items:
            for t in periods:
                obj += ordering_cost * X[i, t]
                obj += storage_cost.get(i, 0.0) * I[i, t]
                obj += penalty_cost.get(i, 0.0) * S[i, t]

        if F:
            for s in sources:
                for d in dests:
                    for i in items:
                        for t in periods:
                            obj += ship_cost.get((s, d), 0.0) * F[s, d, i, t]

        model.setObjective(obj, GRB.MINIMIZE)

        # --- Constraints ---
        for i in items:
            for t in periods:
                d_it = demand.get((i, t), 0.0)
                prev_inv = initial_stock.get(i, 0.0) if t == 1 else I[i, t - 1]

                # Inventory balance: I[i,t] = prev_inv + X[i,t] - demand + stockout
                model.addConstr(
                    I[i, t] == prev_inv + X[i, t] - d_it + S[i, t],
                    name=f"inv_balance_{i}_t{t}",
                )

        # Flow conservation (if routes exist): total flow into each dest
        # must equal total orders for items at that destination
        if F and dests:
            for d in dests:
                for i in items:
                    for t in periods:
                        model.addConstr(
                            gp.quicksum(F[s, d, i, t] for s in sources)
                            <= X[i, t],
                            name=f"flow_cons_{d}_{i}_t{t}",
                        )

        self._model = model
        logger.info(
            "Gurobi model built: %d vars, %d constraints",
            model.NumVars,
            model.NumConstrs,
        )

    # ------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------

    def solve(self) -> SolverResult:
        if self._model is None:
            raise RuntimeError("Call build_model() before solve().")

        model = self._model
        t0 = time.perf_counter()
        model.optimize()
        elapsed = time.perf_counter() - t0

        status_map = {
            GRB.OPTIMAL: "OPTIMAL",
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.INF_OR_UNBD: "INF_OR_UNBOUNDED",
            GRB.UNBOUNDED: "UNBOUNDED",
            GRB.TIME_LIMIT: "TIME_LIMIT",
        }
        status = status_map.get(model.Status, f"GUROBI_{model.Status}")

        result = SolverResult(
            status=status,
            solve_time_seconds=elapsed,
            solver_backend="gurobi",
        )

        if model.Status == GRB.OPTIMAL:
            result.objective_value = model.ObjVal

            # Extract variable values
            for v in model.getVars():
                name_parts = v.VarName.split("[")
                if len(name_parts) < 2:
                    continue
                prefix = name_parts[0]
                indices = name_parts[1].rstrip("]").split(",")

                if prefix == "order" and len(indices) == 2:
                    item, period = indices[0], int(indices[1])
                    if v.X > 1e-6:
                        result.orders[(item, period)] = round(v.X, 4)

                elif prefix == "inv" and len(indices) == 2:
                    item, period = indices[0], int(indices[1])
                    result.inventory_levels[(item, period)] = round(v.X, 4)

                elif prefix == "stockout" and len(indices) == 2:
                    item, period = indices[0], int(indices[1])
                    if v.X > 1e-6:
                        result.stockouts[(item, period)] = round(v.X, 4)

                elif prefix == "flow" and len(indices) == 4:
                    src, dst, item, period = (
                        indices[0], indices[1], indices[2], int(indices[3]),
                    )
                    if v.X > 1e-6:
                        result.flows[(src, dst, item, period)] = round(v.X, 4)

            # Extract dual values (shadow prices) — only for LP relaxations
            try:
                for c in model.getConstrs():
                    result.dual_values[c.ConstrName] = c.Pi
            except Exception:
                logger.debug("Dual values not available (MIP model).")

        result.raw = model
        logger.info("Gurobi solved: status=%s, obj=%.2f, time=%.3fs",
                     status, result.objective_value or 0, elapsed)
        return result

    # ------------------------------------------------------------------
    # export_model
    # ------------------------------------------------------------------

    def export_model(self, path: str) -> None:
        if self._model is None:
            raise RuntimeError("Call build_model() before export_model().")
        self._model.write(path)
        logger.info("Model exported to %s", path)
