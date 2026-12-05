"""The gym environment, in the shape the harness's ``run_episode`` expects.

Shared by training (``vagen/training/agent_loop/gym_loop.py``) and evaluation
(``vagen/evaluation/``); it lives here because the eval path must not import verl.
"""

from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace

from vagen.envs._common.observations import (
    _normalize_images,
    convert_obs_to_content,
    extract_success,
)

logger = logging.getLogger(__name__)


def _accepts_response(step, *, via_kwargs: bool = False) -> bool:
    """Whether ``step`` takes ``response_token_ids`` (or, if ``via_kwargs``, ``**kwargs``)."""
    try:
        params = inspect.signature(step).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "response_token_ids"
        or (via_kwargs and p.kind is inspect.Parameter.VAR_KEYWORD)
        for p in params
    )


class GymEnvAdapter:
    """The gym environment, in the shape the runner expects.

    Two differences to bridge: the env reports ``done`` where the runner distinguishes
    terminated from truncated, and it speaks in observation dicts where the harness
    speaks in messages.
    """

    def __init__(self, env, env_name: str, kwargs: dict, score_names=()):
        self.env, self.env_name, self.kwargs = env, env_name, kwargs
        self.success = False
        # Only enabled scores: each becomes a metric, and a disabled one would plot as zero.
        self.state_scores: dict[str, float] = {name: 0.0 for name in score_names}
        # Well-formed-turn rate; only reported by envs whose info has `format_correct`.
        self.turns_seen = 0
        self.turns_well_formed = 0
        self.reports_format = False

    async def reset(self, seed=None):
        obs, info = await self.env.reset(seed=seed)
        return self._message(obs), info

    async def system_prompt(self):
        return self._message(await self.env.system_prompt(), role="system")

    async def step(self, response, response_token_ids=None, tokenizer=None):
        """Apply a client response through the legacy text-oriented gym boundary.

        The optional arguments keep direct adapter callers source-compatible; harnesses
        always pass the response object.
        """
        if isinstance(response, str):
            response = SimpleNamespace(
                text=response,
                token_ids=response_token_ids,
                tokenizer=tokenizer,
            )
        action = response.text
        try:
            # Span-placed rewards need the emitted tokens; plain gym envs don't take them.
            kwargs = {}
            if _accepts_response(self.env.step):
                kwargs = {
                    "response_token_ids": response.token_ids,
                    "tokenizer": response.tokenizer,
                }
            obs, reward, done, info = await self.env.step(action, **kwargs)
        except Exception as exc:  # noqa: BLE001 - one bad action must not kill the batch
            logger.error("environment %r failed on action %r: %s", self.env_name, action, exc)
            # Ends the episode rather than pretending the step happened. Reported as
            # terminated, since there is no state left to bootstrap from.
            return self._message({"obs_str": "Environment Error"}), 0.0, True, False, {"env_error": True}

        self.success = extract_success(info)
        for key in self.state_scores:
            self.state_scores[key] += float(info.get(f"state_reward/{key}", 0.0) or 0.0)
        if "format_correct" in info:
            self.reports_format = True
            self.turns_seen += 1
            self.turns_well_formed += bool(info["format_correct"])
        # Turn-limit endings arrive as info["truncated"] (see TurnLimit): bootstrap, don't terminate.
        truncated = bool((info or {}).get("truncated", False))
        return self._message(obs), reward, bool(done) and not truncated, truncated, info

    async def close(self):
        await self.env.close()

    def finalized_state_scores(self, turns: int) -> dict[str, float]:
        """Return auxiliary metrics under the reward's episode aggregation rule."""
        finalize = getattr(self.env, "finalize_episode_scores", None)
        return (
            finalize(self.state_scores, turns)
            if callable(finalize)
            else dict(self.state_scores)
        )

    @property
    def state_reward_aggregation(self) -> str:
        return str(getattr(self.env, "aggregation", "per_turn"))

    @property
    def state_reward_horizon(self) -> int:
        return int(getattr(self.env, "episode_horizon", 1))

    def _message(self, obs: dict, role: str = "user") -> dict:
        mm = obs.get("multi_modal_input", {}) or {}
        # Only images reach multi_modal_data; fail here rather than deep in get_rope_index.
        unsupported = [k for k in mm if k not in ("<image>",) and mm.get(k)]
        if unsupported:
            raise NotImplementedError(
                f"environment {self.env_name!r} returned {unsupported} in multi_modal_input; "
                f"only '<image>' is carried into training. Supporting another modality "
                f"means lifting it here and adding it to multi_modal_data in _outputs."
            )
        images = _normalize_images(mm.get("<image>", []) or [])
        return {"role": role, "content": convert_obs_to_content(obs, **self.kwargs), "images": images}
