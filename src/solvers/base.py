"""
AbstractSolver — base class for the Strategy Pattern.

Every concrete solver (Gurobi, OR-Tools, future engines) must
subclass this ABC and implement ``build_model`` and ``solve``.
The interface guarantees a uniform ``SolverResult`` output regardless
of which backend is active, so the Lambda handler and analysis layer
never know or care which engine ran.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from src.config import SolverConfig
from src.models import Forecast, InventoryItem, LogisticsRoute


# ---------------------------------------------------------------------------
# Canonical result object
# ---------------------------------------------------------------------------

@dataclass
class SolverResult:
    """
    Solver-agnostic output container.

    Attributes
    ----------
    status : str
        Solver status string (e.g. "OPTIMAL", "INFEASIBLE", "TIME_LIMIT").
    objective_value : float | None
        Optimal objective value, or None if not solved.
    orders : dict[tuple[str, int], float]
        Mapping of ``(item_id, period) → order_quantity``.
    inventory_levels : dict[tuple[str, int], float]
        Mapping of ``(item_id, period) → ending_inventory``.
    stockouts : dict[tuple[str, int], float]
        Mapping of ``(item_id, period) → unmet_demand``.
    flows : dict[tuple[str, str, str, int], float]
        Mapping of ``(source, dest, item_id, period) → shipped_qty``.
    solve_time_seconds : float
        Wall-clock time the solver spent.
    dual_values : dict[str, float]
        Constraint name → dual (shadow) price.  Empty for MIP models.
    solver_backend : str
        Name of the backend that produced this result.
    raw : Any
        Backend-specific raw model/solution object for ad-hoc inspection.
    """
    status: str = "UNSOLVED"
    objective_value: Optional[float] = None
    orders: dict[tuple[str, int], float] = field(default_factory=dict)
    inventory_levels: dict[tuple[str, int], float] = field(default_factory=dict)
    stockouts: dict[tuple[str, int], float] = field(default_factory=dict)
    flows: dict[tuple[str, str, str, int], float] = field(default_factory=dict)
    solve_time_seconds: float = 0.0
    dual_values: dict[str, float] = field(default_factory=dict)
    solver_backend: str = ""
    raw: Any = None


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class AbstractSolver(ABC):
    """
    Strategy interface for supply-chain optimisers.

    Lifecycle
    ---------
    1. ``__init__``   — accept configuration knobs.
    2. ``build_model`` — translate data into the backend's internal model.
    3. ``solve``       — run the optimisation, return a ``SolverResult``.
    4. ``export_model`` (optional) — write ``.lp`` / ``.mps`` for audit.

    Concrete subclasses **must** implement ``build_model`` and ``solve``.
    """

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        self.config = config or SolverConfig()

    # ------------------------------------------------------------------
    # Required overrides
    # ------------------------------------------------------------------

    @abstractmethod
    def build_model(
        self,
        inventory: Sequence[InventoryItem],
        forecasts: Sequence[Forecast],
        routes: Sequence[LogisticsRoute],
        planning_horizon: int,
    ) -> None:
        """
        Translate domain data into the backend's internal model
        representation.  Must be called before ``solve()``.
        """

    @abstractmethod
    def solve(self) -> SolverResult:
        """
        Optimise the model built by ``build_model`` and return a
        ``SolverResult``.
        """

    # ------------------------------------------------------------------
    # Optional overrides
    # ------------------------------------------------------------------

    def export_model(self, path: str) -> None:
        """
        Write the model to a file (``.lp``, ``.mps``, etc.) for audit.
        Default implementation raises NotImplementedError.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support model export."
        )

    # ------------------------------------------------------------------
    # Convenience: build + solve in one call
    # ------------------------------------------------------------------

    def optimize(
        self,
        inventory: Sequence[InventoryItem],
        forecasts: Sequence[Forecast],
        routes: Sequence[LogisticsRoute],
        planning_horizon: int,
    ) -> SolverResult:
        """
        End-to-end convenience wrapper: ``build_model`` → ``solve``.
        """
        self.build_model(inventory, forecasts, routes, planning_horizon)
        return self.solve()
