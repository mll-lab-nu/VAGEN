"""How an environment declares that its agent's reasoning can be scored, and the factory
that wraps it accordingly.

An environment opts in by setting ``STATE_REWARD_SPEC`` (inheriting :class:`HasStateReward`
is optional; :func:`state_reward_spec_of` duck-types). The spec is env-specific and lives
next to the environment; this package keeps only the shared parts -- scorer selection, the
judge client, F1 scorers, span helpers, and the wrapper.
"""

from __future__ import annotations

from typing import Any, Optional

from vagen.envs._common.rewards.judge import NullJudge, shared_judge
from vagen.envs._common.rewards.state import (
    DEFAULT_SCORE_BASE,
    TAGS,
    StateRewardSpec,
    StateRewardWrapper,
)
from vagen.envs._common.turn_limit import TurnLimit

#: Key in ``envs[].config`` (not ``trainer``): the setting belongs to the environment, and
#: evaluation, which has no trainer, needs it too.
STATE_REWARD_KEY = "state_reward"


class HasStateReward:
    """Mixin for an environment whose agent's descriptions can be scored.

    Subclasses set ``STATE_REWARD_SPEC``. Inheriting it is optional -- the attribute is
    what counts -- but the base makes the capability greppable and gives somewhere for
    this docstring to live.
    """

    #: What the reward needs from this environment. None means "not supported".
    STATE_REWARD_SPEC: Optional[StateRewardSpec] = None


def state_reward_spec_of(env_cls: Any) -> Optional[StateRewardSpec]:
    """The spec an environment class declares, or None if it declares none."""
    spec = getattr(env_cls, "STATE_REWARD_SPEC", None)
    return spec if isinstance(spec, StateRewardSpec) else None


def supports_state_reward(env_cls: Any) -> bool:
    return state_reward_spec_of(env_cls) is not None


def _enabled(settings: dict) -> dict[str, float]:
    """Enabled reward name -> configured scale, in publication order."""
    return {
        name: float(settings[name].get("reward", 0.0))
        for name in TAGS
        if (settings.get(name) or {}).get("enable", False)
    }


def state_reward_names(env_config: Optional[dict]) -> tuple[str, ...]:
    """Which state rewards this environment config switches on, in publication order.

    Read straight from the config so a caller can name the metrics it is about to record
    without building the environment first.
    """
    cfg = (env_config or {}).get(STATE_REWARD_KEY) or {}
    return tuple(name for name in TAGS if (cfg.get(name) or {}).get("enable", False))


def build_env(
    env_cls: Any, env_config: Optional[dict], max_turns: Optional[int] = None
):
    """Construct an environment from its config, ready to run (training and evaluation).

    ``max_turns`` is applied outermost via :class:`~vagen.envs.TurnLimit`, so it counts the
    steps that actually happened. ``state_reward`` is popped before the environment sees the
    dict, since the env config dataclasses reject undeclared keys.
    """
    config = dict(env_config or {})
    settings = config.pop(STATE_REWARD_KEY, None) or {}
    enabled = _enabled(settings)
    if enabled and config.get("prompt_format", "wm") not in {"wm", "free_wm", "wm_think"}:
        raise ValueError(
            "state_reward requires the canonical WM response format; set "
            "prompt_format=wm (or wm_think for a native-thinking model)"
        )
    env = env_cls(env_config=config)
    if enabled:
        env = _with_state_reward(env_cls, env, settings, enabled, max_turns)
    return TurnLimit(env, int(max_turns)) if max_turns else env


def _with_state_reward(
    env_cls: Any, env: Any, settings: dict, enabled: dict[str, float], max_turns: Optional[int]
):
    spec = state_reward_spec_of(env_cls)
    if spec is None:
        raise ValueError(
            f"{getattr(env_cls, '__name__', env_cls)} has a state reward switched on in its "
            f"config but declares no STATE_REWARD_SPEC. Write one next to the environment "
            f"(see vagen/envs/sokoban/state_reward_spec.py) and set it on the class."
        )
    scorer = str(settings.get("scorer", "judge"))
    base_url = settings.get("judge_base_url")
    model = settings.get("judge_model")
    if scorer == "judge" and (not base_url or not model):
        # A judge that never answers would score every description zero; refuse instead.
        raise ValueError(
            "a state reward is switched on but judge_base_url/judge_model are not set in "
            "the same config block. Start a judge first (scripts/launch_judge.sh) and "
            "point these at it, the way the eval configs point at their model server."
        )

    aggregation = str(settings.get("aggregation", "per_turn"))
    if aggregation == "episode_mean" and not max_turns:
        raise ValueError(
            "state_reward aggregation=episode_mean requires max_turns so its fixed "
            "episode shaping budget is defined"
        )

    # Scorer, credit site, aggregation and prediction_scoring are validated by the wrapper.
    return StateRewardWrapper(
        env=env,
        spec=spec,
        judge=shared_judge(str(base_url), str(model)) if scorer == "judge" else NullJudge(),
        enabled=enabled,
        score_base=float(settings.get("score_base", DEFAULT_SCORE_BASE)),
        credit_site=str(settings.get("credit_site", "section_end")),
        aggregation=aggregation,
        scorer=scorer,
        episode_horizon=int(max_turns or 1),
        prediction_scoring=str(settings.get("prediction_scoring", "state")),
    )
