"""Context policies, by name.

A custom ``BaseHarness`` is reachable two ways, in training and evaluation alike:

    @register_harness("mine")            # then `harness: mine`
    class MyHarness(BaseHarness): ...

    harness: mypkg.harnesses:MyHarness   # an import path, with nothing to register

The import path suits eval yamls, where no decorator would have run. In training,
``actor_rollout_ref.model.external_lib`` imports the registering module in every worker.
"""

from __future__ import annotations

import importlib
from typing import Callable

from vagen.harness._common import BaseHarness
from vagen.harness.compact import CompactHarness
from vagen.harness.concat import ConcatHarness
from vagen.harness.no_concat import NoConcatHarness

HARNESSES: dict[str, type[BaseHarness]] = {
    "concat": ConcatHarness,
    "no_concat": NoConcatHarness,
    "compact": CompactHarness,
}


def register_harness(name: str) -> Callable[[type], type]:
    """Register a ``BaseHarness`` subclass under ``name``.

    Refuses to rebind a name to a *different* class; re-registering the same class is fine
    (verl imports the module once per worker).
    """
    def decorator(cls: type) -> type:
        _require_harness(cls, name)
        existing = HARNESSES.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"harness {name!r} is already registered to {existing.__qualname__}; "
                f"pick another name rather than shadowing it."
            )
        HARNESSES[name] = cls
        return cls
    return decorator


def resolve_harness(name: str) -> type[BaseHarness]:
    """The class for ``name``: a registered name, or an import path.

    An import path is ``module:Class`` or ``module.Class``. It is checked against
    ``BaseHarness`` before it is returned, so a path naming some other class fails here
    rather than at the first ``run_episode`` with an AttributeError.
    """
    if name in HARNESSES:
        return HARNESSES[name]
    if "." not in name and ":" not in name:
        raise ValueError(
            f"unknown harness {name!r}; choose from {sorted(HARNESSES)}, or give an "
            f"import path like 'mypkg.harnesses:MyHarness'."
        )
    module_name, _, attr = name.rpartition(":") if ":" in name else name.rpartition(".")
    try:
        cls = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"could not import harness {name!r}: {exc}") from exc
    _require_harness(cls, name)
    return cls


def _require_harness(cls, name: str) -> None:
    if not (isinstance(cls, type) and issubclass(cls, BaseHarness)):
        raise TypeError(
            f"{name} resolved to {cls!r}, which does not subclass BaseHarness -- so the "
            "harness run_episode(client, env) contract is not guaranteed."
        )


def budget_mode(name: str) -> str:
    """Which built-in's token accounting (``vagen/harness/_common/budget.py``) applies to
    ``name``: a custom policy is accounted as the built-in it subclasses."""
    cls = resolve_harness(name)
    if issubclass(cls, CompactHarness):
        return "compact"
    if issubclass(cls, NoConcatHarness):
        return "no_concat"
    return "concat"


def build_harness(name: str, **kwargs) -> BaseHarness:
    """Instantiate by name or import path, failing with the available options."""
    return resolve_harness(name)(**kwargs)


__all__ = ["BaseHarness", "ConcatHarness", "NoConcatHarness", "CompactHarness",
           "HARNESSES", "build_harness", "budget_mode", "register_harness",
           "resolve_harness"]
