"""Shared token accounting: what has to hold for a mode to produce an episode.

    C     rollout.max_model_len          hard. The engine refuses past it.
    n_p   data.max_prompt_length         a row's prompt region
    n_r   data.max_response_length       a row's response region -- the real bound
    g     response_length_per_turn       one generation, and the floor below which one
                                         is not worth making
    E     max_env_response_per_turn      one observation, after the processor has
                                         expanded its images
    T     max_turns                      environment steps in an episode
    k     trainer.compact_summary_budget the largest a summary may be
    m     trainer.compact_budget         optional: close conversations earlier than the
                                         region would

``S``, the system prompt, comes from the environment, so it is measured at runtime and
nothing here can see it. Each generation is bounded by the room left in ``n_r``, so the
static checks only cover what no runtime can recover from:

**Refusals**

    k <= g                      a summary is a generation, clamped to that limit
    k + |req| + g + E + floor <= n_r
                                or every conversation closes before its first turn

**Warnings** (worst cases a real rollout may never reach)

    T*g <= n_r                  concat's episode, if every turn used its full allowance
    2k <= m                     the optional trigger set somewhere unhelpful

Apart from the compaction refusal, ``E`` is only the ceiling one observation is cut to
(``context_limits``) and sizes neither ``n_r`` nor ``C``: a worst-case ceiling must not
inflate a requirement.
What overflows anyway is truncated, image-aware, at the batch boundary.

For scale, Sokoban vision on Qwen3.5: S=370 (free_think prompt), one observation 80
tokens opening and 96 mid-episode on a 96x96 frame.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass


class BudgetError(ValueError):
    """The configured numbers cannot produce an episode.

    Raised before the rollout wherever the failure is decidable from config alone.
    """


@dataclass(frozen=True)
class Budgets:
    """The numbers a mode has to work inside. ``compact_*`` are compact-only."""

    prompt_len: int                      # n_p
    response_len: int                    # n_r
    per_turn: int                        # g
    max_turns: int                       # T
    env_response: int = 0                # E
    context: int | None = None           # C; None means "whatever the regions allow"
    compact_budget: int | None = None    # m
    summary_budget: int | None = None    # k
    summary_request_len: int = 0         # |req|
    #: False when ``per_turn`` is the whole response region standing in for an unset
    #: per-turn budget; ``T*g`` is then meaningless and not checked.
    per_turn_configured: bool = True

    @property
    def row(self) -> int:
        """A conversation's total room: prompt region plus response region."""
        return self.prompt_len + self.response_len

    @property
    def window(self) -> int:
        """The tightest hard bound on one conversation."""
        return min(self.context, self.row) if self.context else self.row

    @property
    def window_name(self) -> str:
        return ("rollout.max_model_len" if self.context and self.context < self.row
                else "max_prompt_length + max_response_length")


def default_summary_budget(compact_budget: int, per_turn: int) -> int:
    """``k`` when it is not configured: a quarter of what it must fit inside."""
    return max(1, min(per_turn, compact_budget // 4))


#: ``E`` when a spec does not set ``max_env_response_per_turn``: a flat ceiling, since an
#: observation's size is a property of the environment, far above any shipped env's.
DEFAULT_MAX_ENV_RESPONSE = 2048


def check(mode: str, b: Budgets) -> None:
    """Raise if ``mode`` cannot run inside ``b``. Silent when it can."""
    if b.per_turn > b.response_len:
        raise BudgetError(
            f"response_length_per_turn={b.per_turn} exceeds "
            f"data.max_response_length={b.response_len}: a single generation does not fit "
            f"the response region it is written to."
        )
    if b.context and b.per_turn > b.context:
        raise BudgetError(
            f"response_length_per_turn={b.per_turn} exceeds rollout.max_model_len={b.context}."
        )

    if mode == "concat" and b.per_turn_configured:
        episode = b.max_turns * b.per_turn
        if episode > b.response_len:
            # A warning: generation is bounded by the room left and overflow is truncated.
            warnings.warn(
                f"concat keeps the whole episode in one conversation, so its response "
                f"region holds every turn: max_turns={b.max_turns} x "
                f"response_length_per_turn={b.per_turn} = {episode} tokens, against "
                f"data.max_response_length={b.response_len}. Turns will be generated "
                f"against the room left rather than the full allowance, and anything over "
                f"is truncated -- but if episodes really do run that long, use "
                f"trainer.harness=compact or lower max_turns.",
                stacklevel=2,
            )
        if episode > b.window:
            warnings.warn(
                f"the whole episode needs {episode} tokens ({episode} tokens of turns), "
                f"against a window of {b.window} ({b.window_name}). This is the worst case; "
                f"generation is bounded by the room left and the overflow is truncated, but "
                f"the numbers do not leave headroom for it.",
                stacklevel=2,
            )

    if mode == "compact":
        _check_compact(b)


def _check_compact(b: Budgets) -> None:
    """The two things compaction needs that no runtime can recover from."""
    k = b.summary_budget
    if not k or k <= 0:
        raise BudgetError("trainer.harness=compact needs a positive trainer.compact_summary_budget")
    if k > b.per_turn:
        raise BudgetError(
            f"trainer.compact_summary_budget={k} exceeds "
            f"response_length_per_turn={b.per_turn}: the summary is a generation like any "
            f"other, and the client clamps it to that limit -- so the reservation would be "
            f"larger than anything that can be written into it."
        )

    # A conversation must be able to buy a turn: the summary and its request, one
    # generation, the observation it pays for (the one place E is charged), and the floor.
    floor = min(b.per_turn, max(1, b.response_len // 4))
    needed = k + b.summary_request_len + b.per_turn + b.env_response + floor
    detail = (f"compact_summary_budget={k} + the summary request ({b.summary_request_len}) "
              f"+ response_length_per_turn={b.per_turn} + "
              f"max_env_response_per_turn={b.env_response} + a floor of {floor}")
    if needed > b.response_len:
        raise BudgetError(
            f"a conversation has no room to buy a turn: {detail} = {needed}, against "
            f"data.max_response_length={b.response_len}. Every conversation would close "
            f"at or before its first turn. Lower compact_summary_budget, "
            f"response_length_per_turn or max_env_response_per_turn, or raise "
            f"max_response_length."
        )

    # Not checked: whether `m` can hold a conversation. The true threshold depends on the
    # system prompt, so a too-small `m` is caught at runtime as CompactionMakesNoProgress.
    m = b.compact_budget
    if m and 2 * k > m:
        warnings.warn(
            f"trainer.compact_summary_budget={k} is more than half of "
            f"trainer.compact_budget={m}, so the optional budget trigger will close "
            f"conversations that a summary of its own size could not usefully compress. "
            f"Raise compact_budget above {2 * k}, or leave it unset and let the response "
            f"region decide.",
            stacklevel=3,
        )


def context_limits(mode: str, b: Budgets) -> tuple[int, int]:
    """``(opening, continuation)``: the most context one call may add, enforced live.

    Context is everything the model did not generate (system prompt, observation, summary),
    measured with image placeholders expanded. An opening call becomes the row's prompt
    region, so it is bounded by ``n_p`` -- the one check that sees ``S``. A continuation
    carries one observation, bounded by ``E``; under no_concat every call opens a
    conversation, so the prompt region binds too, and under compact the summary request
    travels the same path.
    """
    opening = b.prompt_len
    continuation = min(b.env_response, opening) if mode == "no_concat" else b.env_response
    if mode == "compact":
        continuation = max(continuation, b.summary_request_len)
    return opening, continuation
