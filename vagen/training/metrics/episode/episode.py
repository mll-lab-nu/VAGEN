"""Episode-scoped training metrics, comparable across harnesses."""

from collections import defaultdict

import numpy as np
import torch
from verl import DataProto

from vagen.training.filters.reward_variance.reward_variance import group_reward_variances
from vagen.training.metrics._common.registry import register_metric


@register_metric("episode_score")
def episode_score(data: DataProto) -> dict[str, float]:
    """Reward per *episode*, which is the only form comparable across harnesses.

    verl's ``critic/score/mean`` averages ``token_level_scores.sum(-1)`` over rows. In
    concat an episode is one row and that is the episode reward; in no_concat and compact
    an episode becomes several rows, and whether the reward is spread over them or written
    on the last one, the per-row mean comes out as ``episode_reward / rows_per_episode``.

    Summed within an episode, then reduced over episodes, so it equals what validation
    reports regardless of how the harness split the episode up.
    """
    scores = data.batch.get("token_level_scores")
    if scores is None:
        raise KeyError("token_level_scores is not on the batch")
    per_row = (
        scores.sum(dim=-1).detach().cpu().numpy()
        if isinstance(scores, torch.Tensor)
        else np.asarray(scores).sum(axis=-1)
    )

    episode_ids = data.non_tensor_batch.get("episode_id")
    if episode_ids is None:
        # Concat already has one row per episode, so the row mean is the episode mean.
        totals = np.asarray(per_row, dtype=float)
    else:
        acc: dict[str, float] = defaultdict(float)
        for eid, s in zip(episode_ids, per_row):
            acc[str(eid)] += float(s)
        totals = np.array(list(acc.values()), dtype=float)

    if totals.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    return {"min": float(totals.min()), "max": float(totals.max()), "mean": float(totals.mean())}


@register_metric("episode_turns")
def episode_turns(data: DataProto) -> dict[str, float]:
    """How many turns the episodes in this batch actually ran.

    verl's own ``num_turns/*`` metric reads ``__num_turns__``, which VAGEN fills with 1
    per row by construction -- so the only turn count on the dashboard reports every
    episode as single-turn no matter how long it was, and a run whose episodes collapse
    to one turn (a broken action parser, say) looks exactly like a healthy one. The agent
    loop already records the real count as ``episode_turns``; this is what puts it where
    it can be read.

    Deduplicated by ``episode_id``: in no_concat and compact mode one episode becomes
    several rows that each carry the same count, and averaging over rows would weight
    long episodes by how many rows they happened to be split into. In concat mode an
    episode is one row and the dedup is a no-op.
    """
    turns = data.non_tensor_batch.get("episode_turns")
    if turns is None:
        raise KeyError("episode_turns is not on the batch; the agent loop did not record it")

    episode_ids = data.non_tensor_batch.get("episode_id")
    if episode_ids is not None:
        per_episode: dict[str, float] = {}
        for eid, t in zip(episode_ids, turns):
            per_episode.setdefault(str(eid), float(t))
        values = np.array(list(per_episode.values()), dtype=float)
    else:
        values = np.asarray(turns, dtype=float)

    if values.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


@register_metric("reward_variance")
def reward_variance(data: DataProto, ddof=0) -> float:
    """Mean over prompt groups of the within-group variance of episode reward totals."""
    variances, _ = group_reward_variances(data, ddof)
    return float(np.mean(list(variances.values()))) if variances else 0.0
