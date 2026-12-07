"""FrozenLake's side of the state reward: the goal and holes relative to the player.

Same relation vocabulary as Sokoban (see vagen/envs/sokoban/state_reward_spec.py).
"""

from __future__ import annotations

import re

import numpy as np

from vagen.envs._common.rewards import StateRewardSpec
from vagen.envs._common.rewards.spatial import (
    closed_vocab_relations,
    relation_judge_prompt,
    relative_relations,
)

_OBJECT_CLAUSE = re.compile(
    r"\b(?:the\s+|a\s+|another\s+)?(?P<object>goal|hole)(?:\s*\d+)?\b"
    r"(?P<clause>.*?)"
    r"(?=(?:,?\s+and\s+)?(?:there\s+is\s+)?(?:the\s+|a\s+|another\s+)?"
    r"\b(?:goal|hole)(?:\s*\d+)?\b|$)"
)


def exact_relations(text: str) -> list[dict]:
    """Parse the closed-vocabulary relation sentence printed in the wm prompt."""
    return closed_vocab_relations(text, _OBJECT_CLAUSE)


def relations(env) -> list[dict]:
    """Where the goal and every hole are, relative to the player, right now."""
    desc = env.gym_env.desc
    return relative_relations(
        env._get_player_position(),
        (("goal", np.argwhere(desc == b"G")), ("hole", np.argwhere(desc == b"H"))),
    )


JUDGE_PROMPT = relation_judge_prompt(
    '"goal" or "hole". Any hole -- "hole1", "a hole", "the hole" -- is "hole".'
)


SPEC = StateRewardSpec(
    relations=relations,
    judge_prompt=JUDGE_PROMPT,
    exact_parser=exact_relations,
    object_weights={"goal": 0.5, "hole": 0.5},
)
