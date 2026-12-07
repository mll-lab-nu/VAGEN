"""Two-timescale credit assignment for multi-turn trajectories.

The estimator uses token time within an action and turn time across environment
transitions. The implementation lives here, rather than in ``_common``; shared code
contains contracts, not a concrete advantage estimator.
"""

from __future__ import annotations

import math

import torch

from vagen.algorithms._common import (
    AdvantageInputs,
    advantage_estimator,
    register_algorithm,
)
from vagen.algorithms._common.packing import _backward_gae, _pack


def _variable_clock_gae(packed, seam, gamma_turn: float, lambda_turn: float, lambda_token: float):
    """One GAE recursion with token time inside actions and turn time across them.

    A compaction seam ends a turn in the token stream but no environment step follows it,
    so crossing it is free (``gamma = lambda = 1``).
    """
    turn, dtype = packed.boundary() & ~seam, packed.seq_v.dtype
    gamma = torch.where(turn, gamma_turn, 1.0).to(dtype)
    lam = torch.where(seam, 1.0, torch.where(turn, lambda_turn, lambda_token)).to(dtype)
    return _backward_gae(packed.seq_r, packed.seq_v, packed.valid, gamma, lam)


@advantage_estimator("bi_level_gae", needs_critic=True, undiscounted=True)
def compute_bi_level_gae(inputs: AdvantageInputs):
    """Compute variable-clock bi-level GAE.

    ``algorithm.gamma`` is the token clock and must remain 1.0 (enforced by the trainer),
    so verbosity cannot change the effective inter-turn discount.  ``gamma_turn`` is the
    only temporal discount between environment actions.
    """
    gamma_turn = float(inputs.param("gamma_turn", 0.95))
    lambda_turn = float(inputs.param("lambda_turn", 0.95))
    lambda_token = float(inputs.param("lambda_token", 1.0))
    bi_level_mix = float(inputs.param("bi_level_mix", 0.75))
    for name, value in (
        ("gamma_turn", gamma_turn),
        ("lambda_turn", lambda_turn),
        ("lambda_token", lambda_token),
        ("bi_level_mix", bi_level_mix),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"algorithm.{name} must be finite and in [0, 1], got {value}")

    with torch.no_grad():
        packed = _pack(inputs)
        seam = packed.seam(inputs.ends_with_summary)

        # Token transitions are undiscounted; crossing an environment transition spends
        # gamma_turn and lambda_turn once, so the horizon does not depend on verbosity.
        token_adv = _variable_clock_gae(packed, seam, gamma_turn, lambda_turn, lambda_token)
        if bi_level_mix != 1.0:
            # Interpolate towards ordinary token GAE (alpha=0: token clock everywhere).
            token_adv_default = _variable_clock_gae(packed, seam, 1.0, lambda_token, lambda_token)
            token_adv = token_adv_default + bi_level_mix * (token_adv - token_adv_default)

        return packed.emit(
            advantages=packed.scatter(token_adv),
            returns=packed.scatter(token_adv + packed.seq_v),
        )


SPEC = register_algorithm("bi_level_gae", compute_bi_level_gae)

__all__ = ["SPEC", "compute_bi_level_gae"]
