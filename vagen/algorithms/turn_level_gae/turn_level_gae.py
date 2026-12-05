"""Turn-level GAE implementation."""

import torch

from vagen.algorithms._common import AdvantageInputs, advantage_estimator, register_algorithm
from vagen.algorithms._common.packing import _backward_gae, _pack, _turn_index
from vagen.algorithms._common.params import IGNORE_RETURN


@advantage_estimator("turn_level_gae", needs_critic=True, sentinel_returns=True)
def compute_turn_level_gae(inputs: AdvantageInputs):
    """Turn-level GAE: one decision per turn, whatever rows the turn occupies.

    The recursion runs over turns rather than tokens -- a turn's reward is everything it
    collected, its value is the critic at its *first* model-output token -- and the
    resulting advantage is broadcast to every token of that turn.

    ★ First, not last. ``V(s_t)`` is the value of the state the turn acts from, which is
    the position before any of its tokens have been emitted. The critic at the turn's
    last token has already seen nearly the whole turn and is answering a different
    question. The broadcast is not an approximation: an autoregressive policy factorises as
    ``log pi(turn) = sum_j log pi(token_j)``, so the per-token coefficient in the
    turn-level policy gradient is exactly the turn's advantage.

    Returns are written only at each turn's first token, the rest left at the sentinel,
    because the critic is being asked for a turn-level value and only that position
    carries one. ``value_mask`` is what stops it training on the rest.

    Turns are found from the token stream rather than assumed to be rows, so this works
    under every context policy.
    """
    gamma, lam = float(inputs.config.gamma), float(inputs.config.lam)

    with torch.no_grad():
        packed = _pack(inputs)
        valid, seq_r, seq_v = packed.valid, packed.seq_r, packed.seq_v
        boundary = packed.boundary()

        # A turn's first token: the one after a boundary, plus the sequence's own start.
        start = torch.zeros_like(boundary)
        start[:, 1:] = boundary[:, :-1]
        start[:, 0] = valid[:, 0]
        start = start & valid
        n_turns = int(boundary.sum(dim=1).max().item()) or 1
        # Padding counts past the last turn; clamp so it lands in a real slot (its r is 0).
        turn_of = _turn_index(boundary).clamp(max=n_turns - 1)

        # scatter_add_, not scatter_: several tokens share a turn slot, and a plain
        # scatter would keep whichever wrote last.
        turn_r = torch.zeros((valid.shape[0], n_turns), dtype=seq_v.dtype, device=seq_v.device)
        turn_r.scatter_add_(1, turn_of, seq_r)
        turn_v = torch.zeros_like(turn_r)
        turn_v.scatter_add_(1, turn_of, torch.where(start, seq_v, torch.zeros_like(seq_v)))
        turn_count = torch.zeros_like(turn_r)
        turn_count.scatter_add_(1, turn_of, boundary.to(turn_r.dtype))

        turn_adv = _backward_gae(turn_r, turn_v, turn_count > 0, gamma, lam)
        seq_adv = torch.gather(turn_adv, 1, turn_of) * valid
        seq_ret = torch.gather(turn_adv + turn_v, 1, turn_of)

        return packed.emit(
            advantages=packed.scatter(seq_adv),
            # Only a turn's first token carries a return; value_mask keeps the critic
            # off the sentinel everywhere else.
            returns=packed.scatter(seq_ret, where=start, fill=IGNORE_RETURN),
            value_mask=packed.scatter_flag(start),
        )


SPEC = register_algorithm("turn_level_gae", compute_turn_level_gae)

__all__ = ["SPEC", "compute_turn_level_gae"]
