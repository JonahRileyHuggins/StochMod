"""SBML constrained tau-leap stochastic simulator."""

from __future__ import annotations

from typing import Any

from stochmod.log import configure_logging

__all__ = ["StochasticModule", "configure_logging"]


def __getattr__(name: str) -> Any:
    if name == "StochasticModule":
        from stochmod._facade import StochasticModule

        return StochasticModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
