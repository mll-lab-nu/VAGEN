"""Example sets for the structured (wm / wm_think) Sokoban system prompt.

``SokobanEnvConfig.prompt_examples`` (or, when the config leaves it unset, the
``SOKOBAN_PROMPT_EXAMPLES`` environment variable) selects:

  current   (default) ``CURRENT_EXAMPLES``.
  balanced  three examples with the box on-axis with the player (as in every generated
            start state) and both on-axis and off-axis targets.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

PROMPT_EXAMPLES_ENV = "SOKOBAN_PROMPT_EXAMPLES"
PROMPT_EXAMPLES_CHOICES = ("current", "balanced")
STRUCTURED_FORMATS = ("wm", "wm_think", "free_wm")

# (perception, reasoning, prediction, answer)
CURRENT_EXAMPLES: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "The box is below and right of the player, and the target is below and right of the player",
        "I should move right to align my column with the box and the target",
        "The box will be below and same column of the player, and the target will be below and same column of the player",
        "Right",
    ),
    (
        "The box is above and left of the player, and the target is above and same column of the player",
        "I should move up to align my row with the box and reach the target's row position",
        "The box will be same row and left of the player, and the target will be same row and same column of the player",
        "Up",
    ),
    (
        "The box is same row and right of the player, and the target is same row and left of the player",
        "I should move right to push the box right while keeping the target on my left",
        "The box will be same row and right of the player, and the target will be same row and left of the player",
        "Right",
    ),
)

# Layouts:
#   1. player (2,1), box (2,2), target (2,4); Right -> player (2,2), box (2,3)
#   2. player (3,2), box (2,2), target (1,3); Up    -> player (2,2), box (1,2)
#   3. player (2,4), box (2,3), target (3,2); Left  -> player (2,3), box (2,2)
BALANCED_EXAMPLES: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "The box is same row and right of the player, and the target is same row and right of the player",
        "The box is directly to my right and the target is further right on the same row, so I should push the box right",
        "The box will be same row and right of the player, and the target will be same row and right of the player",
        "Right",
    ),
    (
        "The box is above and same column of the player, and the target is above and right of the player",
        "The box is directly above me and the target is one row higher and to the right, so I should push the box up into the target's row first",
        "The box will be above and same column of the player, and the target will be above and right of the player",
        "Up",
    ),
    (
        "The box is same row and left of the player, and the target is below and left of the player",
        "The box is directly to my left and the target is further left and one row lower, so I should push the box left into the target's column first",
        "The box will be same row and left of the player, and the target will be below and left of the player",
        "Left",
    ),
)


def resolve_prompt_examples(value: Optional[str]) -> str:
    """Config value wins; unset falls back to $SOKOBAN_PROMPT_EXAMPLES, then 'current'."""
    if value is None or str(value).strip() == "":
        value = os.environ.get(PROMPT_EXAMPLES_ENV, "") or "current"
    value = str(value).strip().lower()
    if value not in PROMPT_EXAMPLES_CHOICES:
        raise ValueError(f"prompt_examples must be one of {PROMPT_EXAMPLES_CHOICES}, got {value!r}")
    return value


def render_examples(examples, think_style: bool = False) -> str:
    """Render example blocks; ``think_style`` (wm_think) ends each reasoning with '.'."""
    dot = "." if think_style else ""
    parts = []
    for i, (perc, reason, pred, ans) in enumerate(examples, 1):
        parts.append(
            f"Example {i}:\n<perception>{perc}</perception>\n<reasoning>{reason}{dot}</reasoning>\n"
            f"<prediction>{pred}</prediction>\n<answer>{ans}</answer>\n"
        )
    return "\n" + "\n".join(parts)
