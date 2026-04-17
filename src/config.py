"""
Central configuration for ASCOE.

All tuneable parameters, environment variable loading, and default values
live here so no magic constants leak into business logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SolverBackend(str, Enum):
    """Available solver backends."""
    GUROBI = "gurobi"
    ORTOOLS = "ortools"


@dataclass(frozen=True)
class CostDefaults:
    """Default cost coefficients when CSV values are missing."""
    ordering_cost_per_unit: float = 10.0
    holding_cost_per_unit: float = 2.0
    stockout_penalty_per_unit: float = 50.0
    max_order_quantity: int = 500


@dataclass(frozen=True)
class SolverConfig:
    """Solver-level knobs."""
    backend: SolverBackend = SolverBackend.GUROBI
    time_limit_seconds: float = 25.0  # stay under Lambda 29-s timeout
    mip_gap: float = 0.01             # 1% optimality gap tolerance
    verbose: bool = False
    export_model_file: Optional[str] = None  # path for .lp / .mps export


@dataclass(frozen=True)
class AWSConfig:
    """AWS-related configuration, loaded from environment."""
    s3_bucket: str = field(
        default_factory=lambda: os.environ.get("ASCOE_S3_BUCKET", "ascoe-data")
    )
    s3_data_prefix: str = "data/"
    s3_results_prefix: str = "results/"
    s3_history_prefix: str = "history/"
    s3_reports_prefix: str = "reports/"
    region: str = field(
        default_factory=lambda: os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    )


@dataclass(frozen=True)
class AppConfig:
    """Top-level application config aggregating all sub-configs."""
    costs: CostDefaults = field(default_factory=CostDefaults)
    solver: SolverConfig = field(default_factory=SolverConfig)
    aws: AWSConfig = field(default_factory=AWSConfig)
    planning_horizon: int = 12  # number of time periods


# Singleton default config — importable everywhere
DEFAULT_CONFIG = AppConfig()
