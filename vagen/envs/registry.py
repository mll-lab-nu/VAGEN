"""Environment registry backed by ``vagen/configs/env_registry.yaml``; classes import lazily."""
from __future__ import annotations

import functools
import importlib
import os
from typing import Dict, Type

import yaml

_REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "env_registry.yaml")


@functools.lru_cache(maxsize=None)
def _paths() -> Dict[str, str]:
    """Registry name -> ``module.ClassName``."""
    with open(os.path.abspath(_REGISTRY_PATH)) as f:
        return dict(yaml.safe_load(f).get("env_registry", {}))


def list_envs() -> list:
    """All registered environment names (nothing is imported)."""
    return list(_paths())


@functools.lru_cache(maxsize=None)
def get_env_cls(name: str) -> Type:
    """Import and return the class registered as ``name``; import errors propagate."""
    paths = _paths()
    if name not in paths:
        raise KeyError(f"Unknown env name: {name}. Available: {list(paths)}")
    module_name, class_name = paths[name].rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)
