"""Gym-style async contract implemented by the built-in environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple


class GymImageEnv(ABC):
    """Async gym environment with optional image observations.

    Every observation (from ``system_prompt``, ``reset`` and ``step``) is a dict::

        {"obs_str": "... <image> ...", "multi_modal_input": {"<image>": [PIL.Image, ...]}}

    ``multi_modal_input`` is optional; when present, the number of ``<image>``
    placeholders in ``obs_str`` must equal the number of images. ``info`` may carry
    ``success`` (bool), which is logged.

    Concat rollouts build ``sys + init_obs + res_0 + step_obs_1 + res_1 + ...``;
    no-concat rollouts build ``sys + step_obs_i + res_i`` per step.
    """

    def __init__(self, env_config: Dict[str, Any]):
        self.config = env_config

    @abstractmethod
    async def close(self) -> None:
        """Release renderers, subprocesses, GPU memory, etc."""

    @abstractmethod
    async def system_prompt(self) -> Dict[str, Any]:
        """The system-level observation."""

    @abstractmethod
    async def reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Start an episode; return ``(obs, info)``."""

    @abstractmethod
    async def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Apply the agent's text action; return ``(obs, reward, done, info)``."""
