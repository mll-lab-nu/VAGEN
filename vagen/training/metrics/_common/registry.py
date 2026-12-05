"""Registry for selectable training metrics."""

from typing import Any

from vagen.training.registry import make_register

METRIC_REGISTRY: dict[str, Any] = {}
register_metric = make_register(METRIC_REGISTRY, "metric")

__all__ = ["METRIC_REGISTRY", "register_metric"]
