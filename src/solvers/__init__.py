"""
Solver Strategy Pattern — package init and factory.

Usage::

    from src.solvers import create_solver, SolverBackend

    solver = create_solver(SolverBackend.GUROBI)
    result = solver.solve(inventory, forecasts, routes, config)
"""

from src.config import SolverBackend
from src.solvers.base import AbstractSolver, SolverResult

_REGISTRY: dict[SolverBackend, type[AbstractSolver]] = {}


def register_solver(backend: SolverBackend):
    """Class decorator that registers a solver implementation."""
    def decorator(cls: type[AbstractSolver]):
        _REGISTRY[backend] = cls
        return cls
    return decorator


def create_solver(backend: SolverBackend, **kwargs) -> AbstractSolver:
    """
    Factory function — instantiate the right solver by backend name.

    Parameters
    ----------
    backend : SolverBackend
        Which engine to use.
    **kwargs
        Forwarded to the solver constructor.

    Raises
    ------
    ValueError
        If the requested backend is not registered.
    """
    if backend not in _REGISTRY:
        available = ", ".join(b.value for b in _REGISTRY)
        raise ValueError(
            f"Unknown solver backend '{backend.value}'. "
            f"Available: [{available}]"
        )
    return _REGISTRY[backend](**kwargs)


# Import concrete implementations so their @register_solver decorators fire
from src.solvers.gurobi_solver import GurobiOptimizer   # noqa: E402, F401
from src.solvers.ortools_solver import ORToolsOptimizer  # noqa: E402, F401

__all__ = [
    "AbstractSolver",
    "SolverResult",
    "create_solver",
    "GurobiOptimizer",
    "ORToolsOptimizer",
]
