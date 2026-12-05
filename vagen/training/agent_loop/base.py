"""Shared base for VAGEN's VERL gym agent loops.

verl constructs an agent loop per rollout via hydra, so ``__init__`` only reads config and
the environment-class import is cached at module level instead.
"""

from __future__ import annotations

import importlib

from verl.experimental.agent_loop.agent_loop import AgentLoopBase

# env name -> class, shared by every agent loop instance in this worker process.
_ENV_CLASS_CACHE: dict[str, type] = {}


class VagenGymAgentLoopBase(AgentLoopBase):
    """Config plumbing common to the concat and no-concat gym loops."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Module paths only; the classes themselves are imported on first use, so a
        # worker never pays for environments this run does not touch.
        self.env_registry_paths = dict(self.config.env_registry.items())
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    def resolve_env_class(self, env_name: str) -> type:
        """Import and cache the environment class registered under ``env_name``."""
        if env_name not in _ENV_CLASS_CACHE:
            if env_name not in self.env_registry_paths:
                raise KeyError(f"Unknown env: {env_name}. Available: {list(self.env_registry_paths.keys())}")
            module_path, class_name = self.env_registry_paths[env_name].rsplit(".", 1)
            _ENV_CLASS_CACHE[env_name] = getattr(importlib.import_module(module_path), class_name)
        return _ENV_CLASS_CACHE[env_name]
