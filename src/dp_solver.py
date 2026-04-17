"""
Dynamic Programming Solvers for ASCOE.

Two DP engines for academic demonstration and comparison with Gurobi/OR-Tools:

1. ``SingleEchelonDP``  — single-item, single-location backward induction.
2. ``MultiEchelonDP``   — two-level (warehouse → store) joint optimisation.

Both support stochastic demand by sampling from a normal distribution
parameterised by the forecast's expected demand and confidence interval.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from src.models import Forecast, InventoryItem, LogisticsRoute

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class DPResult:
    """
    Output of a DP solver run.

    Attributes
    ----------
    expected_cost : float
        Total expected cost over the planning horizon.
    policy : dict[int, dict[int, int]]
        ``{period: {inventory_state: optimal_order_qty}}``.
    value_function : dict[int, dict[int, float]]
        ``{period: {inventory_state: expected_cost_to_go}}``.
    item_id : str
        The item this policy applies to.
    """
    expected_cost: float = 0.0
    policy: dict[int, dict[int, int]] = field(default_factory=dict)
    value_function: dict[int, dict[int, float]] = field(default_factory=dict)
    item_id: str = ""


@dataclass
class MultiEchelonDPResult:
    """
    Output of a multi-echelon DP solver run.

    Attributes
    ----------
    expected_cost : float
        Total expected cost across both echelons.
    warehouse_policy : dict
        ``{period: {(wh_inv, store_inv): order_to_warehouse}}``.
    transfer_policy : dict
        ``{period: {(wh_inv, store_inv): transfer_wh_to_store}}``.
    item_id : str
        The item this policy applies to.
    """
    expected_cost: float = 0.0
    warehouse_policy: dict = field(default_factory=dict)
    transfer_policy: dict = field(default_factory=dict)
    item_id: str = ""


# ---------------------------------------------------------------------------
# 1. Single-Echelon DP
# ---------------------------------------------------------------------------

class SingleEchelonDP:
    """
    Backward-induction DP for a single item at a single location.

    State:  ``s_t`` = current inventory level (discretised to integers).
    Action: ``a_t`` = order quantity (0 … max_order).
    Transition: ``s_{t+1} = s_t + a_t - D_t``  (clipped at 0).

    Cost per period::

        g(s, a) = C_order * a
                + C_hold  * max(0, s + a - D)
                + C_penalty * max(0, D - s - a)
    """

    def __init__(
        self,
        ordering_cost: float = 10.0,
        holding_cost: float = 2.0,
        stockout_penalty: float = 50.0,
        max_order: int = 200,
        max_inventory: int = 500,
        demand_samples: int = 20,
        seed: Optional[int] = 42,
    ) -> None:
        self.ordering_cost = ordering_cost
        self.holding_cost = holding_cost
        self.stockout_penalty = stockout_penalty
        self.max_order = max_order
        self.max_inventory = max_inventory
        self.demand_samples = demand_samples
        self._rng = np.random.default_rng(seed)

    def solve(
        self,
        item: InventoryItem,
        forecasts: Sequence[Forecast],
        planning_horizon: int,
    ) -> DPResult:
        """
        Run backward induction for a single item.

        Parameters
        ----------
        item : InventoryItem
        forecasts : sequence of Forecast
            Only forecasts matching ``item.item_id`` are used.
        planning_horizon : int

        Returns
        -------
        DPResult
        """
        # Filter forecasts for this item, sorted by period
        item_fcsts = sorted(
            [f for f in forecasts if f.item_id == item.item_id],
            key=lambda f: f.period,
        )
        periods = list(range(1, planning_horizon + 1))

        # Use item-specific costs if provided
        c_hold = item.storage_cost_per_unit
        c_penalty = item.stockout_penalty
        c_order = self.ordering_cost

        # Demand samples per period  (stochastic)
        demand_scenarios: dict[int, np.ndarray] = {}
        for t in periods:
            fcst = next((f for f in item_fcsts if f.period == t), None)
            if fcst:
                mu = fcst.expected_demand
                # CI ~ 1.96 * sigma → sigma ≈ CI / 1.96
                sigma = max(fcst.confidence_interval / 1.96, 0.01)
                samples = self._rng.normal(mu, sigma, self.demand_samples)
                samples = np.maximum(samples, 0).astype(int)
            else:
                samples = np.zeros(self.demand_samples, dtype=int)
            demand_scenarios[t] = samples

        states = list(range(0, self.max_inventory + 1))
        actions = list(range(0, self.max_order + 1))

        # Value function: V[t][s] = expected cost-to-go from state s at period t
        V: dict[int, dict[int, float]] = {}
        policy: dict[int, dict[int, int]] = {}

        # Terminal value: V[T+1] = 0 for all states
        V[planning_horizon + 1] = {s: 0.0 for s in states}

        # Backward induction
        for t in reversed(periods):
            V[t] = {}
            policy[t] = {}
            demands = demand_scenarios[t]

            for s in states:
                best_cost = float("inf")
                best_action = 0

                for a in actions:
                    if s + a > self.max_inventory:
                        break  # pruning: can't exceed max inventory

                    # Expected cost over demand scenarios
                    total_cost = 0.0
                    for d in demands:
                        # Immediate cost
                        holding = max(0, s + a - d)
                        stockout = max(0, d - s - a)
                        immediate = (
                            c_order * a
                            + c_hold * holding
                            + c_penalty * stockout
                        )

                        # Next state
                        next_s = max(0, min(s + a - d, self.max_inventory))
                        future = V[t + 1].get(next_s, 0.0)
                        total_cost += immediate + future

                    expected = total_cost / len(demands)
                    if expected < best_cost:
                        best_cost = expected
                        best_action = a

                V[t][s] = best_cost
                policy[t][s] = best_action

        # Expected cost from initial state
        init_state = min(int(item.current_stock), self.max_inventory)
        expected_cost = V[1].get(init_state, 0.0)

        logger.info(
            "SingleEchelonDP solved for item '%s': expected_cost=%.2f",
            item.item_id, expected_cost,
        )

        return DPResult(
            expected_cost=expected_cost,
            policy=policy,
            value_function=V,
            item_id=item.item_id,
        )


# ---------------------------------------------------------------------------
# 2. Multi-Echelon DP (Warehouse → Store)
# ---------------------------------------------------------------------------

class MultiEchelonDP:
    """
    Two-level DP: Warehouse and Store.

    State:  ``(I_W, I_S)`` = inventory at warehouse and store.
    Actions:
        - ``X_W`` = order from external supplier to warehouse.
        - ``X_S`` = transfer from warehouse to store.
    Transitions:
        - ``I_W' = I_W + X_W - X_S``
        - ``I_S' = I_S + X_S - D``  (demand only hits the store)

    Cost::

        g = C_order * X_W
          + C_ship  * X_S
          + C_hold_W * max(0, I_W')
          + C_hold_S * max(0, I_S')
          + C_penalty * max(0, D - I_S - X_S)

    Uses coarser state discretisation to keep the state space tractable.
    """

    def __init__(
        self,
        ordering_cost: float = 10.0,
        shipping_cost: float = 5.0,
        holding_cost_warehouse: float = 1.0,
        holding_cost_store: float = 2.0,
        stockout_penalty: float = 50.0,
        max_order: int = 100,
        max_wh_inventory: int = 200,
        max_store_inventory: int = 150,
        state_step: int = 10,
        demand_samples: int = 10,
        seed: Optional[int] = 42,
    ) -> None:
        self.ordering_cost = ordering_cost
        self.shipping_cost = shipping_cost
        self.holding_cost_wh = holding_cost_warehouse
        self.holding_cost_store = holding_cost_store
        self.stockout_penalty = stockout_penalty
        self.max_order = max_order
        self.max_wh_inv = max_wh_inventory
        self.max_store_inv = max_store_inventory
        self.state_step = state_step
        self.demand_samples = demand_samples
        self._rng = np.random.default_rng(seed)

    def _discretise(self, max_val: int) -> list[int]:
        """Generate discretised state values."""
        return list(range(0, max_val + 1, self.state_step))

    def solve(
        self,
        item: InventoryItem,
        forecasts: Sequence[Forecast],
        routes: Sequence[LogisticsRoute],
        planning_horizon: int,
        initial_wh_stock: Optional[float] = None,
    ) -> MultiEchelonDPResult:
        """
        Run backward induction for a two-level supply chain.

        Parameters
        ----------
        item : InventoryItem
            Store-level inventory item.
        forecasts : sequence of Forecast
        routes : sequence of LogisticsRoute
            Used to extract average shipping cost if available.
        planning_horizon : int
        initial_wh_stock : float | None
            Starting warehouse inventory. Defaults to 2× store stock.

        Returns
        -------
        MultiEchelonDPResult
        """
        item_fcsts = sorted(
            [f for f in forecasts if f.item_id == item.item_id],
            key=lambda f: f.period,
        )
        periods = list(range(1, planning_horizon + 1))

        # Costs
        c_order = self.ordering_cost
        c_ship = self.shipping_cost
        if routes:
            c_ship = sum(r.shipping_cost for r in routes) / len(routes)
        c_hold_w = self.holding_cost_wh
        c_hold_s = item.storage_cost_per_unit
        c_penalty = item.stockout_penalty

        # Initial stocks
        init_store = min(int(item.current_stock), self.max_store_inv)
        init_wh = min(
            int(initial_wh_stock if initial_wh_stock is not None else item.current_stock * 2),
            self.max_wh_inv,
        )

        # Demand scenarios
        demand_scenarios: dict[int, np.ndarray] = {}
        for t in periods:
            fcst = next((f for f in item_fcsts if f.period == t), None)
            if fcst:
                mu = fcst.expected_demand
                sigma = max(fcst.confidence_interval / 1.96, 0.01)
                samples = self._rng.normal(mu, sigma, self.demand_samples)
                samples = np.maximum(samples, 0).astype(int)
            else:
                samples = np.zeros(self.demand_samples, dtype=int)
            demand_scenarios[t] = samples

        # Discretised state spaces
        wh_states = self._discretise(self.max_wh_inv)
        store_states = self._discretise(self.max_store_inv)
        order_actions = list(range(0, self.max_order + 1, self.state_step))

        # Value function: V[t][(iw, is)] = cost-to-go
        V: dict[int, dict[tuple[int, int], float]] = {}
        wh_policy: dict[int, dict[tuple[int, int], int]] = {}
        xfer_policy: dict[int, dict[tuple[int, int], int]] = {}

        V[planning_horizon + 1] = {
            (iw, ist): 0.0 for iw in wh_states for ist in store_states
        }

        for t in reversed(periods):
            V[t] = {}
            wh_policy[t] = {}
            xfer_policy[t] = {}
            demands = demand_scenarios[t]

            for iw in wh_states:
                for ist in store_states:
                    best_cost = float("inf")
                    best_xw = 0
                    best_xs = 0

                    for xw in order_actions:
                        if iw + xw > self.max_wh_inv:
                            break

                        # Transfer: can't transfer more than warehouse has
                        max_transfer = min(iw + xw, self.max_store_inv - ist)
                        transfer_actions = list(
                            range(0, max(0, max_transfer) + 1, self.state_step)
                        )

                        for xs in transfer_actions:
                            total = 0.0
                            for d in demands:
                                # Transitions
                                new_wh = iw + xw - xs
                                new_store_raw = ist + xs - d
                                stockout = max(0, -new_store_raw)
                                new_store = max(0, min(new_store_raw, self.max_store_inv))
                                new_wh = max(0, min(new_wh, self.max_wh_inv))

                                # Snap to grid
                                new_wh_snap = min(wh_states, key=lambda x: abs(x - new_wh))
                                new_store_snap = min(store_states, key=lambda x: abs(x - new_store))

                                # Costs
                                cost = (
                                    c_order * xw
                                    + c_ship * xs
                                    + c_hold_w * max(0, new_wh)
                                    + c_hold_s * max(0, new_store)
                                    + c_penalty * stockout
                                )
                                future = V[t + 1].get((new_wh_snap, new_store_snap), 0.0)
                                total += cost + future

                            expected = total / len(demands)
                            if expected < best_cost:
                                best_cost = expected
                                best_xw = xw
                                best_xs = xs

                    V[t][(iw, ist)] = best_cost
                    wh_policy[t][(iw, ist)] = best_xw
                    xfer_policy[t][(iw, ist)] = best_xs

        # Snap initial state to grid
        init_wh_snap = min(wh_states, key=lambda x: abs(x - init_wh))
        init_store_snap = min(store_states, key=lambda x: abs(x - init_store))
        expected_cost = V[1].get((init_wh_snap, init_store_snap), 0.0)

        logger.info(
            "MultiEchelonDP solved for item '%s': expected_cost=%.2f",
            item.item_id, expected_cost,
        )

        return MultiEchelonDPResult(
            expected_cost=expected_cost,
            warehouse_policy=wh_policy,
            transfer_policy=xfer_policy,
            item_id=item.item_id,
        )
