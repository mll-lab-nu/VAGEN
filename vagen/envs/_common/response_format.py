"""Canonical response formats shared by every environment.

Environment implementations own their action vocabulary and reward semantics.  The
shape of a model response is repository-wide protocol, so its tags and ordering live
here rather than in five independent regular expressions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Mapping

PERCEPTION = "perception"
REASONING = "reasoning"
PREDICTION = "prediction"
ANSWER = "answer"

WM_FORMAT = (
    "<perception>...</perception>"
    "<reasoning>...</reasoning>"
    "<prediction>...</prediction>"
    "<answer>...</answer>"
)

_TAG_ALIASES = {
    PERCEPTION: (PERCEPTION, "observation"),
    REASONING: (REASONING, "think", "thought"),
    PREDICTION: (PREDICTION,),
    ANSWER: (ANSWER, "action"),
}
_NATIVE_BOX = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.DOTALL)
# Content that never crosses a canonical tag, so a strict match cannot absorb a duplicate.
_UNTAGGED = rf"(?:(?!</?(?:{PERCEPTION}|{REASONING}|{PREDICTION}|{ANSWER})>).)*"


@dataclass(frozen=True)
class ResponseSections:
    perception: str = ""
    reasoning: str = ""
    prediction: str = ""
    answer: str = ""
    native_thinking: str = ""
    format_correct: bool = False
    used_native_answer: bool = False


def _tag(name: str) -> str:
    return rf"<{name}>(.*?)</{name}>"


def _strict_tag(name: str) -> str:
    return rf"<{name}>({_UNTAGGED})</{name}>"


def _after_thinking(response: str) -> str:
    """Text after a closed thinking block, whose drafts are never actions."""
    return response.rpartition("</think>")[2]


def loose_section(response: str, name: str) -> str:
    """Extract a malformed section for rollout salvage, never for format credit."""
    for alias in _TAG_ALIASES[name]:
        match = re.search(_tag(alias), response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    for alias in _TAG_ALIASES[name]:
        match = re.search(
            rf"^\s*{alias}\s*:\s*(.+)$", response, re.MULTILINE | re.IGNORECASE
        )
        if match:
            return match.group(1).strip()
    return ""


def _native_thinking_prefix(response: str, body_tag: str) -> tuple[str, str]:
    """Return (thinking, remainder) for explicit or template-opened thinking.

    Engines that enforce a thinking budget can insert ``</think>`` while the model later
    emits its own close as well. The final close before the structured body is therefore
    the real boundary; earlier closes remain part of the native-thinking transcript.
    """
    close = response.rfind("</think>")
    body_start = response.find(f"<{body_tag}>", close + len("</think>"))
    if close >= 0 and body_start >= 0:
        opening = re.match(r"^\s*<think>", response)
        start = opening.end() if opening else 0
        return response[start:close].strip(), response[close + len("</think>"):]
    return "", response


def parse_wm_sections(response: str, *, allow_native_thinking: bool = False) -> ResponseSections:
    """Parse the canonical WM suffix, optionally after native model thinking.

    Strict correctness requires the complete response, apart from surrounding
    whitespace, to use perception -> reasoning -> prediction -> answer.  Legacy tags
    and labels are read only so an environment may salvage an action while withholding
    format reward.
    """
    native_thinking, body = (
        _native_thinking_prefix(response, PERCEPTION)
        if allow_native_thinking
        else ("", response)
    )
    pattern = re.compile(
        rf"^\s*{_strict_tag(PERCEPTION)}\s*{_strict_tag(REASONING)}\s*"
        rf"{_strict_tag(PREDICTION)}\s*{_strict_tag(ANSWER)}\s*$",
        re.DOTALL,
    )
    match = pattern.match(body)
    if match:
        return ResponseSections(
            perception=match.group(1).strip(),
            reasoning=match.group(2).strip(),
            prediction=match.group(3).strip(),
            answer=match.group(4).strip(),
            native_thinking=native_thinking,
            format_correct=True,
        )
    return ResponseSections(
        perception=loose_section(response, PERCEPTION),
        reasoning=loose_section(response, REASONING),
        prediction=loose_section(response, PREDICTION),
        answer=loose_section(_after_thinking(response), ANSWER),
        native_thinking=native_thinking,
    )


def parse_free_think_sections(response: str, *, allow_native_answer: bool = False) -> ResponseSections:
    """Parse ``<think>...</think><answer>...</answer>``.

    A native-thinking chat template may have emitted the opening ``<think>`` in the
    prompt, so response text beginning inside the block and later closing it is also a
    canonical free-think response.
    """
    reasoning, body = _native_thinking_prefix(response, ANSWER)
    answer_match = re.fullmatch(rf"\s*{_strict_tag(ANSWER)}\s*", body, re.DOTALL)
    if answer_match and (reasoning or "</think>" in response):
        return ResponseSections(
            reasoning=reasoning,
            answer=answer_match.group(1).strip(),
            format_correct=True,
        )

    tail = _after_thinking(response)
    native = _NATIVE_BOX.search(tail) if allow_native_answer else None
    answer = loose_section(tail, ANSWER)
    return ResponseSections(
        reasoning=reasoning or loose_section(response, REASONING),
        answer=answer or (native.group(1).strip() if native else ""),
        used_native_answer=native is not None and not answer,
    )


def parse_answer_sections(response: str, *, lenient: bool = False) -> ResponseSections:
    """Parse answer-only output; ``lenient`` permits preceding native reasoning.

    Drafts may appear only inside closed thinking; otherwise exactly one answer block.
    """
    if lenient:
        thinking, close, tail = response.rpartition("</think>")
        match = re.fullmatch(rf"((?:(?!</?{ANSWER}>).)*){_strict_tag(ANSWER)}\s*", tail, re.DOTALL)
        reasoning = (thinking + close + match.group(1)).strip() if match else ""
        answer_group = 2
    else:
        match = re.fullmatch(rf"\s*{_strict_tag(ANSWER)}\s*", response, re.DOTALL)
        reasoning = ""
        answer_group = 1
    if match:
        return ResponseSections(
            reasoning=reasoning,
            answer=match.group(answer_group).strip(),
            format_correct=True,
        )
    return ResponseSections(
        reasoning=response.strip(),
        answer=loose_section(_after_thinking(response), ANSWER),
    )


def split_actions(text: str, separator: str, maximum: int, *, lower: bool = True) -> list[str]:
    actions = [part.strip() for part in text.split(separator) if part.strip()][:maximum]
    return [action.lower() for action in actions] if lower else actions


def action_count_within_limit(text: str, separator: str, maximum: int) -> bool:
    """Whether an answer contains a non-empty action list within the advertised budget.

    ``split_actions`` remains deliberately forgiving and truncates for diagnostics.  This
    predicate is the strict protocol bit used for format reward and execution: silently
    truncating an over-budget answer must not make that answer format-correct.
    """
    actions = [part.strip() for part in text.split(separator) if part.strip()]
    return 1 <= len(actions) <= maximum


def parse_actions(
    response: str,
    parsers: Mapping[str, Callable[[str], ResponseSections]],
    prompt_format: str,
    action_sep: str,
    max_actions: int,
    *,
    lower: bool = True,
) -> dict:
    """Parse ``response`` with the env's parser for ``prompt_format`` into action fields."""
    if prompt_format not in parsers:
        raise ValueError(f"Unknown prompt format: {prompt_format}")
    sections = parsers[prompt_format](response)
    actions = split_actions(sections.answer, action_sep, max_actions, lower=lower)
    return {
        "perception_content": sections.perception,
        "reasoning_content": sections.reasoning,
        "prediction_content": sections.prediction,
        "action_content": action_sep.join(actions),
        "actions": actions,
        "format_correct": sections.format_correct
        and action_count_within_limit(sections.answer, action_sep, max_actions),
    }


__all__ = [
    "ANSWER",
    "PERCEPTION",
    "PREDICTION",
    "REASONING",
    "ResponseSections",
    "WM_FORMAT",
    "action_count_within_limit",
    "loose_section",
    "parse_actions",
    "parse_answer_sections",
    "parse_free_think_sections",
    "parse_wm_sections",
    "split_actions",
]
