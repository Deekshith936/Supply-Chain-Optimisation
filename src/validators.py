"""
Fail-Fast Validators for ASCOE.

Run *before* any solver touches the data.  Each check raises a
``ValidationError`` with a human-readable message listing every
violation found — not just the first one — so the user can fix all
problems in a single iteration.

Checks
------
1. **Negative demand**        — ``Expected_Demand < 0`` in forecasts.
2. **Negative costs**         — any cost / penalty column < 0 across all CSVs.
3. **Lead-time > horizon**    — a route whose lead-time exceeds the
   planning horizon, meaning orders placed on it can *never* arrive in time.
4. **Orphan items**           — forecast references an Item_ID absent from
   inventory (bonus: catches typos early).
5. **Duplicate keys**         — same (Item_ID, Period_T) appears twice in
   forecasts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

from src.models import Forecast, InventoryItem, LogisticsRoute

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ValidationError(Exception):
    """Aggregated validation failures — one exception, many messages."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        bullet_list = "\n  • ".join(errors)
        super().__init__(
            f"{len(errors)} validation error(s) detected:\n  • {bullet_list}"
        )


# ---------------------------------------------------------------------------
# Individual check functions (pure, side-effect-free)
# ---------------------------------------------------------------------------

def _check_negative_demand(forecasts: Sequence[Forecast]) -> list[str]:
    """Flag every forecast row where Expected_Demand < 0."""
    errors: list[str] = []
    for f in forecasts:
        if f.expected_demand < 0:
            errors.append(
                f"Negative demand: Item '{f.item_id}' period {f.period} "
                f"has Expected_Demand={f.expected_demand}"
            )
    return errors


def _check_negative_costs_inventory(inventory: Sequence[InventoryItem]) -> list[str]:
    """Flag negative Storage_Cost_Per_Unit or Stockout_Penalty."""
    errors: list[str] = []
    for item in inventory:
        if item.storage_cost_per_unit < 0:
            errors.append(
                f"Negative cost: Item '{item.item_id}' has "
                f"Storage_Cost_Per_Unit={item.storage_cost_per_unit}"
            )
        if item.stockout_penalty < 0:
            errors.append(
                f"Negative cost: Item '{item.item_id}' has "
                f"Stockout_Penalty={item.stockout_penalty}"
            )
    return errors


def _check_negative_costs_logistics(routes: Sequence[LogisticsRoute]) -> list[str]:
    """Flag negative Shipping_Cost."""
    errors: list[str] = []
    for r in routes:
        if r.shipping_cost < 0:
            errors.append(
                f"Negative cost: Route '{r.source_id}'→'{r.dest_id}' has "
                f"Shipping_Cost={r.shipping_cost}"
            )
    return errors


def _check_lead_time_exceeds_horizon(
    routes: Sequence[LogisticsRoute],
    planning_horizon: int,
) -> list[str]:
    """Flag routes whose lead-time makes delivery impossible within the horizon."""
    errors: list[str] = []
    for r in routes:
        if r.lead_time < 0:
            errors.append(
                f"Negative lead-time: Route '{r.source_id}'→'{r.dest_id}' has "
                f"Lead_Time={r.lead_time}"
            )
        elif r.lead_time >= planning_horizon:
            errors.append(
                f"Lead-time exceeds horizon: Route '{r.source_id}'→'{r.dest_id}' "
                f"has Lead_Time={r.lead_time} but planning_horizon={planning_horizon}. "
                f"Orders on this route can never arrive in time."
            )
    return errors


def _check_orphan_items(
    inventory: Sequence[InventoryItem],
    forecasts: Sequence[Forecast],
) -> list[str]:
    """Flag forecast Item_IDs that have no matching inventory record."""
    inv_ids = {item.item_id for item in inventory}
    orphans = {f.item_id for f in forecasts} - inv_ids
    return [
        f"Orphan item: Forecast references Item_ID='{oid}' which is "
        f"not present in inventory.csv"
        for oid in sorted(orphans)
    ]


def _check_duplicate_forecast_keys(forecasts: Sequence[Forecast]) -> list[str]:
    """Flag duplicate (Item_ID, Period_T) pairs in forecasts."""
    seen: set[tuple[str, int]] = set()
    errors: list[str] = []
    for f in forecasts:
        key = (f.item_id, f.period)
        if key in seen:
            errors.append(
                f"Duplicate forecast: Item_ID='{f.item_id}', Period_T={f.period} "
                f"appears more than once"
            )
        seen.add(key)
    return errors


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_inputs(
    inventory: Sequence[InventoryItem],
    forecasts: Sequence[Forecast],
    routes: Sequence[LogisticsRoute],
    planning_horizon: int,
) -> None:
    """
    Run **all** fail-fast checks and raise a single ``ValidationError``
    aggregating every violation found.

    Call this immediately after loading CSVs, *before* handing data to
    any solver.

    Parameters
    ----------
    inventory : sequence of InventoryItem
    forecasts : sequence of Forecast
    routes    : sequence of LogisticsRoute
    planning_horizon : int
        Number of time periods in the optimisation window.

    Raises
    ------
    ValidationError
        If one or more checks fail.
    """
    errors: list[str] = []

    errors.extend(_check_negative_demand(forecasts))
    errors.extend(_check_negative_costs_inventory(inventory))
    errors.extend(_check_negative_costs_logistics(routes))
    errors.extend(_check_lead_time_exceeds_horizon(routes, planning_horizon))
    errors.extend(_check_orphan_items(inventory, forecasts))
    errors.extend(_check_duplicate_forecast_keys(forecasts))

    if errors:
        logger.error("Fail-fast validation failed with %d error(s)", len(errors))
        raise ValidationError(errors)

    logger.info(
        "Validation passed: %d inventory items, %d forecast rows, %d routes",
        len(inventory),
        len(forecasts),
        len(routes),
    )
