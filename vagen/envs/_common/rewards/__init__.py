"""Reward contracts and helpers shared by environment implementations."""

from vagen.envs._common.rewards.factory import (
    HasStateReward,
    build_env,
    state_reward_names,
    state_reward_spec_of,
    supports_state_reward,
)
from vagen.envs._common.rewards.judge import NullJudge, StructuredJudge, shared_judge
from vagen.envs._common.rewards.spans import spread, tagged_span, token_offsets, tokens_covering
from vagen.envs._common.rewards.spatial import grouped_f1
from vagen.envs._common.rewards.state import (
    DEFAULT_SCORE_BASE,
    TAGS,
    StateRewardSpec,
    StateRewardWrapper,
)

__all__ = [
    "DEFAULT_SCORE_BASE",
    "HasStateReward",
    "NullJudge",
    "StateRewardSpec",
    "StateRewardWrapper",
    "StructuredJudge",
    "TAGS",
    "build_env",
    "grouped_f1",
    "shared_judge",
    "spread",
    "tagged_span",
    "token_offsets",
    "tokens_covering",
    "state_reward_names",
    "state_reward_spec_of",
    "supports_state_reward",
]
