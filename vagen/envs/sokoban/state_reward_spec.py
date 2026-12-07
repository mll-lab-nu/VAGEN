"""Sokoban's side of the state reward: what the agent is asked to describe, and truth.

Positions are reported relative to the player, because that is what the agent can see
and reason about without a coordinate frame.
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
    r"(?:the\s+|a\s+|another\s+)?(?P<object>box|target)(?:\s*\d+)?\b"
    r"(?P<clause>.*?)"
    r"(?=(?:,?\s+and\s+)?(?:the\s+|a\s+|another\s+)?"
    r"(?:box|target)(?:\s*\d+)?\b|$)"
)


def exact_relations(text: str) -> list[dict]:
    """Parse the closed-vocabulary Sokoban relation sentence deterministically."""
    return closed_vocab_relations(text, _OBJECT_CLAUSE)


def relations(env) -> list[dict]:
    """Where the boxes and targets are, relative to the player, right now."""
    room = env.env.room_state
    players = np.argwhere((room == 5) | (room == 6))
    if not len(players):
        return []
    return relative_relations(
        players[0],
        (("box", np.argwhere((room == 3) | (room == 4))), ("target", np.argwhere(env.env.room_fixed == 2))),
    )


JUDGE_PROMPT = relation_judge_prompt(
    '"box" or "target". Any box -- "box0", "a box", "the box" -- is "box".'
)


# Plain sentences, deliberately. The judge exists to turn a description into structured
# relations; showing the agent the structure instead makes it emit JSON, the judge a
# re-parser of its own output format, and the score a measure of format compliance
# rather than of whether the agent can see where things are. It also flatters the F1,
# because none of the ambiguity the judge is there to absorb ever arises.
EXAMPLES = {
    "state_estimation": (
        "Before acting, say in plain words what you see:\n"
        "<perception>The box is below and in the same column as the player, and the "
        "target is below and in the same column as the player.</perception>"
    ),
    "transition_prediction": (
        "After choosing, say in plain words what will follow:\n"
        "<prediction>The box will be below and in the same column as the player, and the "
        "target will be in the same row and same column as the player.</prediction>"
    ),
}

AXES = """Relations are relative to you: vertical is above/below/same, horizontal is left/right/same.
Each description is scored against the real layout, so inventing objects costs more than
omitting them, and describing something that is not there scores nothing for it."""


SPEC = StateRewardSpec(
    relations=relations,
    judge_prompt=JUDGE_PROMPT,
    exact_parser=exact_relations,
    # A missed target matters as much as the boxes together: the target is what the task
    # is about, while boxes are numerous enough to score well by accident.
    object_weights={"target": 0.5, "box": 0.5},
    examples=EXAMPLES,
    axes=AXES,
)
