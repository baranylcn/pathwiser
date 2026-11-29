"""Pathwiser: dynamic, context-aware workflow-branch selection."""

from __future__ import annotations

import importlib

__version__ = "0.1.0"

_ENGINE_NAMES = (
    "Engine",
    "RouteRequest",
    "RouteResult",
    "Condition",
    "Node",
    "Turn",
    "PathwiserError",
    "InvalidRequestError",
)
__all__ = ["__version__", *_ENGINE_NAMES]


def __getattr__(name: str):
    """``from pathwiser import Engine`` works without importing the engine (and its dependencies) at package import."""
    if name in _ENGINE_NAMES:
        return getattr(importlib.import_module("pathwiser.engine"), name)
    raise AttributeError(f"module 'pathwiser' has no attribute {name!r}")
