"""
HTML Reporting module for ASCOE.

Generates a standalone interactive HTML report using Plotly.
Visualises:
1. Inventory Levels over time (Line chart for each item).
2. Top binding constraints and their Shadow Prices (Bar chart).
"""

from __future__ import annotations

import logging
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.solvers.base import SolverResult
from src.analysis import ShadowPriceReport

logger = logging.getLogger(__name__)


def generate_html_report(
    result: SolverResult,
    shadow_report: ShadowPriceReport,
    run_id: str,
) -> str:
    """
    Generate an interactive HTML report of the optimization run.

    Parameters
    ----------
    result : SolverResult
        The solved model output.
    shadow_report : ShadowPriceReport
        Extracted dual values.
    run_id : str
        The unique execution timestamp/ID.

    Returns
    -------
    str
        Full HTML string ready to be saved as index.html.
    """
    if result.status not in ("OPTIMAL", "FEASIBLE"):
        return f"<html><body><h1>Optimization Failed ({result.status})</h1></body></html>"

    # --- 1. Top Chart: Inventory over Time ---
    # Group inventory levels by item
    item_inventory = defaultdict(list)
    item_periods = defaultdict(list)
    for (item, period), lvl in sorted(result.inventory_levels.items()):
        item_periods[item].append(period)
        item_inventory[item].append(lvl)

    # --- 2. Bottom Chart: Shadow Prices ---
    # Get top 15 highest absolute shadow prices
    sorted_duals = sorted(
        [(k, abs(v), v) for k, v in shadow_report.prices.items() if abs(v) > 1e-6],
        key=lambda x: x[1],
        reverse=True
    )[:15]
    
    dual_names = [x[0] for x in sorted_duals][::-1]  # Reverse for barh chart
    dual_vals = [x[2] for x in sorted_duals][::-1]

    # --- 3. Create Subplots ---
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.6, 0.4],
        subplot_titles=(
            "Inventory Levels Over Time",
            "Top Binding Constraints (Shadow Prices)"
        ),
        vertical_spacing=0.15
    )

    # Add inventory lines
    for item in sorted(item_inventory.keys()):
        fig.add_trace(
            go.Scatter(
                x=item_periods[item],
                y=item_inventory[item],
                mode="lines+markers",
                name=f"Inv: {item}",
            ),
            row=1, col=1
        )

    # Add shadow price bars
    if dual_names:
        fig.add_trace(
            go.Bar(
                x=dual_vals,
                y=dual_names,
                orientation='h',
                name="Shadow Price",
                marker_color='tomato'
            ),
            row=2, col=1
        )

    # Styling
    fig.update_layout(
        title=f"ASCOE Optimization Report (Run: {run_id})",
        height=900,
        width=1200,
        template="plotly_dark",
        showlegend=True,
    )
    
    fig.update_xaxes(title_text="Period", row=1, col=1)
    fig.update_yaxes(title_text="Inventory Level (Units)", row=1, col=1)
    
    fig.update_xaxes(title_text="Marginal Value ($)", row=2, col=1)
    fig.update_yaxes(title_text="Constraint Name", row=2, col=1)

    # Generate full HTML
    logger.info("Generating Plotly HTML report for run %s", run_id)
    html_str = fig.to_html(full_html=True, include_plotlyjs="cdn")
    return html_str
