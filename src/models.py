"""
Domain models for ASCOE.

Typed dataclasses representing rows from each input CSV.
These are the canonical in-memory representation used by the
optimizer, validator, and analysis layers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InventoryItem:
    """A single row from inventory.csv."""
    item_id: str
    current_stock: float
    storage_cost_per_unit: float
    stockout_penalty: float


@dataclass(frozen=True)
class Forecast:
    """A single row from forecasts.csv."""
    item_id: str
    period: int
    expected_demand: float
    confidence_interval: float  # ± half-width around expected_demand


@dataclass(frozen=True)
class LogisticsRoute:
    """A single row from logistics.csv."""
    source_id: str
    dest_id: str
    lead_time: int       # periods
    shipping_cost: float
