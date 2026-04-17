"""
Advanced Analysis Module for ASCOE.

Three analysis capabilities, all operating on a solved ``SolverResult``:

1. **Sensitivity Analysis** — How much must shipping costs change before
   the optimal order plan changes?
2. **Shadow Pricing** — What is the marginal value of one extra unit of
   storage capacity or supply?
3. **Constraint Relaxation** — What happens to the objective if we relax
   specific constraint bounds (e.g. allow slight stockouts, expand
   warehouse capacity)?  Reports the trade-off curve.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

from src.config import SolverConfig
from src.models import Forecast, InventoryItem, LogisticsRoute
from src.solvers.base import AbstractSolver, SolverResult

logger = logging.getLogger(__name__)


# =========================================================================
# Result containers
# =========================================================================

@dataclass
class SensitivityReport:
    """
    Result of a parametric sweep on a single cost parameter.

    Attributes
    ----------
    parameter_name : str
        Human label for the parameter being varied.
    base_value : float
        Original value of the parameter.
    breakpoints : list[dict]
        Each entry: ``{"multiplier": float, "value": float,
        "objective": float, "order_changed": bool}``.
        Sorted by multiplier.
    first_change_multiplier : float | None
        Smallest multiplier at which the optimal orders differ from the
        base case.  ``None`` if orders never change in the tested range.
    """
    parameter_name: str = ""
    base_value: float = 0.0
    breakpoints: list[dict] = field(default_factory=list)
    first_change_multiplier: Optional[float] = None


@dataclass
class ShadowPriceReport:
    """
    Shadow prices extracted from the solved model.

    Attributes
    ----------
    prices : dict[str, float]
        Constraint name → dual value.
        Positive dual = the objective decreases if the RHS increases by 1.
    binding_constraints : list[str]
        Constraints whose slack is zero (active).
    """
    prices: dict[str, float] = field(default_factory=dict)
    binding_constraints: list[str] = field(default_factory=list)


@dataclass
class RelaxationPoint:
    """A single point on the constraint-relaxation trade-off curve."""
    constraint_name: str
    relaxation_delta: float   # how much the RHS was loosened
    new_objective: float      # resulting objective value
    objective_improvement: float  # base_obj - new_obj
    improvement_per_unit: float   # marginal rate


@dataclass
class ConstraintRelaxationReport:
    """
    Trade-off curve for relaxing one or more constraints.

    Attributes
    ----------
    base_objective : float
        Objective value of the original (un-relaxed) model.
    relaxation_curves : dict[str, list[RelaxationPoint]]
        Constraint name → ordered list of relaxation results.
    """
    base_objective: float = 0.0
    relaxation_curves: dict[str, list[RelaxationPoint]] = field(default_factory=dict)


# =========================================================================
# 1. Sensitivity Analysis
# =========================================================================

def run_sensitivity_analysis(
    solver: AbstractSolver,
    inventory: Sequence[InventoryItem],
    forecasts: Sequence[Forecast],
    routes: Sequence[LogisticsRoute],
    planning_horizon: int,
    parameter: str = "shipping_cost",
    multiplier_range: tuple[float, float] = (0.5, 1.5),
    steps: int = 20,
) -> SensitivityReport:
    """
    Parametric sweep: re-solve the model with a cost parameter scaled
    from ``multiplier_range[0]`` to ``multiplier_range[1]`` in equal
    ``steps``.

    Parameters
    ----------
    solver : AbstractSolver
        A *fresh* solver instance (will be re-used for each sweep point).
    parameter : str
        One of ``"shipping_cost"``, ``"storage_cost"``,
        ``"stockout_penalty"``.
    multiplier_range : tuple
        (low_mult, high_mult), e.g. (0.5, 1.5) for ±50%.
    steps : int
        Number of discrete points in the sweep.

    Returns
    -------
    SensitivityReport
    """
    lo, hi = multiplier_range
    step_size = (hi - lo) / max(steps - 1, 1)

    # --- Get base-case solution ---
    base_result = solver.optimize(inventory, forecasts, routes, planning_horizon)
    base_orders = set(base_result.orders.items())

    # Determine which base value to report
    if parameter == "shipping_cost":
        base_val = sum(r.shipping_cost for r in routes) / max(len(routes), 1)
    elif parameter == "storage_cost":
        base_val = sum(i.storage_cost_per_unit for i in inventory) / max(len(inventory), 1)
    elif parameter == "stockout_penalty":
        base_val = sum(i.stockout_penalty for i in inventory) / max(len(inventory), 1)
    else:
        raise ValueError(f"Unknown parameter: {parameter}")

    report = SensitivityReport(parameter_name=parameter, base_value=base_val)

    for idx in range(steps):
        mult = lo + idx * step_size

        # Build mutated data
        if parameter == "shipping_cost":
            mutated_routes = [
                LogisticsRoute(r.source_id, r.dest_id, r.lead_time,
                               r.shipping_cost * mult)
                for r in routes
            ]
            mut_inv, mut_fc = list(inventory), list(forecasts)
        elif parameter == "storage_cost":
            mutated_inv = [
                InventoryItem(i.item_id, i.current_stock,
                              i.storage_cost_per_unit * mult, i.stockout_penalty)
                for i in inventory
            ]
            mut_inv, mut_fc, mutated_routes = mutated_inv, list(forecasts), list(routes)
        else:  # stockout_penalty
            mutated_inv = [
                InventoryItem(i.item_id, i.current_stock,
                              i.storage_cost_per_unit, i.stockout_penalty * mult)
                for i in inventory
            ]
            mut_inv, mut_fc, mutated_routes = mutated_inv, list(forecasts), list(routes)

        try:
            r = solver.optimize(mut_inv, mut_fc, mutated_routes, planning_horizon)
            new_orders = set(r.orders.items())
            changed = new_orders != base_orders

            point = {
                "multiplier": round(mult, 4),
                "value": round(base_val * mult, 4),
                "objective": round(r.objective_value or 0, 4),
                "order_changed": changed,
            }
            report.breakpoints.append(point)

            if changed and report.first_change_multiplier is None:
                report.first_change_multiplier = round(mult, 4)
        except Exception as e:
            logger.warning("Sensitivity sweep failed at mult=%.2f: %s", mult, e)

    return report


# =========================================================================
# 2. Shadow Pricing
# =========================================================================

def extract_shadow_prices(result: SolverResult) -> ShadowPriceReport:
    """
    Extract shadow prices (dual values) from a solved model.

    Works best with pure LP models.  For MIP models, duals may be
    unavailable or approximate.

    Parameters
    ----------
    result : SolverResult
        A result from a successful ``solve()`` call.

    Returns
    -------
    ShadowPriceReport
    """
    report = ShadowPriceReport()

    if not result.dual_values:
        logger.warning(
            "No dual values available. Ensure the model is a pure LP "
            "and the solver supports dual extraction."
        )
        return report

    report.prices = dict(result.dual_values)

    # Identify binding constraints (non-zero dual → constraint is active)
    report.binding_constraints = sorted(
        name for name, dual in result.dual_values.items()
        if abs(dual) > 1e-8
    )

    logger.info(
        "Shadow prices extracted: %d constraints, %d binding",
        len(report.prices),
        len(report.binding_constraints),
    )
    return report


def shadow_price_storage(result: SolverResult) -> dict[str, float]:
    """
    Convenience: return the marginal value of one extra unit of storage
    for each item, by filtering inventory-balance constraint duals.

    Returns
    -------
    dict
        ``{item_id: shadow_price}`` — positive means the objective would
        decrease if storage capacity for that item increased by one unit.
    """
    prices: dict[str, float] = {}
    for name, dual in result.dual_values.items():
        if name.startswith("inv_balance_"):
            # Parse "inv_balance_ITEM_A_t3" → item_id = "ITEM_A"
            parts = name.replace("inv_balance_", "").rsplit("_t", 1)
            if len(parts) == 2:
                item_id = parts[0]
                # Take the max absolute dual across periods as the
                # marginal value for that item
                prices[item_id] = max(
                    prices.get(item_id, 0.0), abs(dual)
                )
    return prices


# =========================================================================
# 3. Constraint Relaxation Analysis
# =========================================================================

def run_constraint_relaxation(
    solver: AbstractSolver,
    inventory: Sequence[InventoryItem],
    forecasts: Sequence[Forecast],
    routes: Sequence[LogisticsRoute],
    planning_horizon: int,
    constraints_to_relax: Optional[dict[str, list[float]]] = None,
) -> ConstraintRelaxationReport:
    """
    Measure how the objective improves as specific constraint bounds are
    loosened.

    For each constraint listed in ``constraints_to_relax``, the model is
    re-solved with the RHS increased by each delta value.  This produces
    a trade-off curve showing the marginal benefit of relaxation.

    Parameters
    ----------
    solver : AbstractSolver
        A solver instance.  ``build_model`` will be called internally.
    constraints_to_relax : dict | None
        Mapping of relaxation type → list of delta values to test.

        Supported relaxation types:
        - ``"stockout_tolerance"`` — reduce the stockout penalty by
          each delta (simulating acceptance of partial service).
        - ``"lead_time_reduction"`` — decrease lead times by each delta
          period (simulating express shipping).

        If ``None``, uses a sensible default:
        ``{"stockout_tolerance": [5, 10, 20, 50]}``.

    Returns
    -------
    ConstraintRelaxationReport
        Trade-off curves for each relaxed constraint.
    """
    if constraints_to_relax is None:
        constraints_to_relax = {
            "stockout_tolerance": [5, 10, 20, 50],
        }

    # --- Base case ---
    base_result = solver.optimize(inventory, forecasts, routes, planning_horizon)
    base_obj = base_result.objective_value or 0.0

    report = ConstraintRelaxationReport(base_objective=base_obj)

    for constraint_type, deltas in constraints_to_relax.items():
        curve: list[RelaxationPoint] = []

        for delta in sorted(deltas):
            try:
                if constraint_type == "stockout_tolerance":
                    # Reduce penalty → model tolerates more stockouts
                    relaxed_inv = [
                        InventoryItem(
                            i.item_id,
                            i.current_stock,
                            i.storage_cost_per_unit,
                            max(0.0, i.stockout_penalty - delta),
                        )
                        for i in inventory
                    ]
                    r = solver.optimize(
                        relaxed_inv, forecasts, routes, planning_horizon
                    )

                elif constraint_type == "lead_time_reduction":
                    # Reduce lead times (floor at 0)
                    relaxed_routes = [
                        LogisticsRoute(
                            rt.source_id,
                            rt.dest_id,
                            max(0, rt.lead_time - int(delta)),
                            rt.shipping_cost,
                        )
                        for rt in routes
                    ]
                    r = solver.optimize(
                        inventory, forecasts, relaxed_routes, planning_horizon
                    )
                else:
                    logger.warning("Unknown relaxation type: %s", constraint_type)
                    continue

                new_obj = r.objective_value or 0.0
                improvement = base_obj - new_obj
                marginal = improvement / delta if delta != 0 else 0.0

                curve.append(RelaxationPoint(
                    constraint_name=constraint_type,
                    relaxation_delta=delta,
                    new_objective=round(new_obj, 4),
                    objective_improvement=round(improvement, 4),
                    improvement_per_unit=round(marginal, 4),
                ))

            except Exception as e:
                logger.warning(
                    "Relaxation failed for %s delta=%.1f: %s",
                    constraint_type, delta, e,
                )

        report.relaxation_curves[constraint_type] = curve
        logger.info(
            "Constraint relaxation '%s': %d points computed",
            constraint_type, len(curve),
        )

    return report
