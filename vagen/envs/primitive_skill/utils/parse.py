"""
Response parsing and reward utilities for the primitive_skill environment.

Formats:
  - free_think: <think>...</think><answer>...</answer>
  - wm: <perception>...</perception><reasoning>...</reasoning><prediction>...</prediction><answer>...</answer>
"""

from __future__ import annotations

from typing import Any, Dict, List

from vagen.envs._common.response_format import (
    parse_actions,
    parse_free_think_sections,
    parse_wm_sections,
)

_PARSERS = {"free_think": parse_free_think_sections, "wm": parse_wm_sections}
PROMPT_FORMATS = frozenset(_PARSERS)


def parse_response(
    response: str,
    prompt_format: str = "free_think",
    action_sep: str = "|",
    max_actions: int = 2,
) -> Dict[str, Any]:
    """Parse an LLM response into actions (case preserved), ``format_correct`` and section texts."""
    return parse_actions(response, _PARSERS, prompt_format, action_sep, max_actions, lower=False)


def compute_reward(
    parsed: Dict[str, Any],
    valid_actions: List[str],
    success: bool,
    stage_reward: float,
    format_reward: float = 0.1,
    success_reward: float = 10.0,
) -> float:
    """Compute step reward.

    - format_reward: given each step if format is correct and actions are valid
    - stage_reward: incremental reward from completing task stages
    - success_reward: given when full task is completed
    """
    reward = 0.0

    # Format bonus (each step if format correct and actions valid)
    if parsed["format_correct"] and len(valid_actions) > 0 and len(valid_actions) == len(parsed["actions"]):
        reward += format_reward

    # Stage progression reward
    reward += stage_reward

    # Success bonus
    if success:
        reward += success_reward

    return reward
