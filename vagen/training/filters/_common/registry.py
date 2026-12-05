"""Registry for selectable training-batch filters."""

from typing import Any

from vagen.training.registry import make_register

FILTER_REGISTRY: dict[str, Any] = {}
register_filter = make_register(FILTER_REGISTRY, "filter")

__all__ = ["FILTER_REGISTRY", "register_filter"]
