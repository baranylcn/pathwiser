"""Exceptions of the decision engine."""

from __future__ import annotations


class PathwiserError(Exception):
    """Base class of every error the engine raises on purpose."""


class InvalidRequestError(PathwiserError, ValueError):
    """The request cannot be scored (missing text, duplicate conditions, too few or too many candidates, ...)."""


class BundleError(PathwiserError):
    """A model bundle is missing, damaged, tampered with or of an unsupported kind."""
