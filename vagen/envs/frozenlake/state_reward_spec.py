"""FrozenLake's side of the state reward: the goal and holes relative to the player.

Same relation vocabulary as Sokoban (see vagen/envs/sokoban/state_reward_spec.py).
"""

from __future__ import annotations

import re

import numpy as np

from vagen.envs._common.rewards import StateRewardSpec

VERTICAL = {-1: "above", 0: "same", 1: "below"}
HORIZONTAL = {-1: "left", 0: "same", 1: "right"}

_VERTICAL_PHRASES = (("above", "above"), ("below", "below"), ("same row", "same"))
_HORIZONTAL_PHRASES = (("left", "left"), ("right", "right"), ("same column", "same"))
_OBJECT_CLAUSE = re.compile(
    r"\b(?:the\s+|a\s+|another\s+)?(?P<object>goal|hole)(?:\s*\d+)?\b"
    r"(?P<clause>.*?)"
    r"(?=(?:,?\s+and\s+)?(?:there\s+is\s+)?(?:the\s+|a\s+|another\s+)?"
    r"\b(?:goal|hole)(?:\s*\d+)?\b|$)"
)


def _one_relation(clause: str, vocabulary):
    found = {value for phrase, value in vocabulary if phrase in clause}
    return next(iter(found)) if len(found) == 1 else None


def exact_relations(text: str) -> list[dict]:
    """Parse the closed-vocabulary relation sentence printed in the wm prompt."""
    lowered = re.sub(r"\s+", " ", text).strip().lower()
    return [
        {
            "object_id": m.group("object"),
            "vertical_relation": _one_relation(m.group("clause"), _VERTICAL_PHRASES),
            "horizontal_relation": _one_relation(m.group("clause"), _HORIZONTAL_PHRASES),
        }
        for m in _OBJECT_CLAUSE.finditer(lowered)
    ]


def relations(env) -> list[dict]:
    """Where the goal and every hole are, relative to the player, right now."""
    desc = env.gym_env.desc
    row, col = env._get_player_position()
    items = []
    for object_id, tile in (("goal", b"G"), ("hole", b"H")):
        for r, c in np.argwhere(desc == tile):
            items.append(
                {
                    "object_id": object_id,
                    "vertical_relation": VERTICAL[int(np.sign(r - row))],
                    "horizontal_relation": HORIZONTAL[int(np.sign(c - col))],
                }
            )
    return items


JUDGE_PROMPT = """Extract the spatial relations described below into JSON.

Output a JSON array. One object per thing mentioned, with exactly these keys:
  "object_id"           "goal" or "hole". Any hole -- "hole1", "a hole", "the hole" -- is "hole".
  "vertical_relation"   "above", "below", "same", or null if not stated.
  "horizontal_relation" "left", "right", "same", or null if not stated.

Relations are relative to the player. Describe only what the text states; do not infer.
If nothing mappable is described, output [].

Text:
{content}

JSON:"""


SPEC = StateRewardSpec(
    relations=relations,
    judge_prompt=JUDGE_PROMPT,
    exact_parser=exact_relations,
    object_weights={"goal": 0.5, "hole": 0.5},
)
