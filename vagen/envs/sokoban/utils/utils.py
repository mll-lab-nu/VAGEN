from __future__ import annotations

from typing import Dict

from vagen.envs._common.response_format import (
    parse_actions,
    parse_answer_sections,
    parse_free_think_sections,
    parse_wm_sections,
)


def _native_wm(response: str):
    return parse_wm_sections(response, allow_native_thinking=True)


_PARSERS = {
    "free_think": lambda r: parse_free_think_sections(r, allow_native_answer=True),
    "wm": parse_wm_sections,
    "wm_think": _native_wm,
    "free_wm": _native_wm,  # legacy alias of wm_think
    "answer": lambda r: parse_answer_sections(r, lenient=True),
}
PROMPT_FORMATS = frozenset(_PARSERS) - {"free_wm"}


def parse_response(
    response: str,
    prompt_format: str = "free_think",
    action_sep: str = ",",
    max_actions: int = 3,
) -> Dict:
    """Parse an environment action response using the repository-wide protocol."""
    return parse_actions(response, _PARSERS, prompt_format, action_sep, max_actions)
