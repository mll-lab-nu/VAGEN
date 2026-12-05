"""
Response parsing and reward utilities for the navigation environment.

Formats:
  - free_think: <think>...</think><answer>...</answer>
  - wm: <perception>...</perception><reasoning>...</reasoning><prediction>...</prediction><answer>...</answer>
  - no_think: <answer>...</answer>
  - eval_mode: only requires <answer>...</answer> (everything else optional, lenient)
"""

from __future__ import annotations

from typing import Any, Dict, List

from vagen.envs._common.response_format import (
    parse_actions,
    parse_answer_sections,
    parse_free_think_sections,
    parse_wm_sections,
)

_PARSERS = {
    "free_think": parse_free_think_sections,
    "wm": parse_wm_sections,
    "no_think": parse_answer_sections,
    "eval_mode": lambda r: parse_answer_sections(r, lenient=True),
}
PROMPT_FORMATS = frozenset(_PARSERS)


def parse_response(
    response: str,
    prompt_format: str = "free_think",
    action_sep: str = "|",
    max_actions: int = 5,
) -> Dict[str, Any]:
    """Parse an LLM response into actions, ``format_correct`` and section texts."""
    return parse_actions(response, _PARSERS, prompt_format, action_sep, max_actions)


def compute_reward(
    parsed: Dict[str, Any],
    valid_actions: List[str],
    success: bool,
    format_reward: float = 0.5,
    per_turn_format_reward: float = 0.0,
    success_reward: float = 10.0,
    is_format_correct_so_far: bool = True,
) -> float:
    """Compute step reward.

    - per_turn_format_reward: given every step if format is correct this turn
    - format_reward: given at episode end only if ALL turns had correct format
    - success_reward: given when goal is reached
    """
    reward = 0.0

    # Per-turn format bonus (given each step if this turn's format is correct)
    if parsed["format_correct"] and valid_actions:
        reward += per_turn_format_reward

    # Success bonus
    if success:
        reward += success_reward
        # End-of-episode format bonus (only if all turns were correct)
        if is_format_correct_so_far and parsed["format_correct"]:
            reward += format_reward

    return reward
