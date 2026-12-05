"""Public declarations for selectable training algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class AlgorithmSpec:
    """One registered algorithm. Its capabilities live in ``registry.py``, keyed by name."""

    name: str
    implementation: Callable


ALGORITHMS: dict[str, AlgorithmSpec] = {}


def register_algorithm(name: str, implementation: Callable) -> AlgorithmSpec:
    existing = ALGORITHMS.get(name)
    if existing is not None and existing.implementation is not implementation:
        raise ValueError(f"algorithm {name!r} is already registered")
    ALGORITHMS[name] = spec = AlgorithmSpec(name=name, implementation=implementation)
    return spec


def registered_algorithms() -> tuple[str, ...]:
    return tuple(sorted(ALGORITHMS))


__all__ = ["ALGORITHMS", "AlgorithmSpec", "register_algorithm", "registered_algorithms"]
