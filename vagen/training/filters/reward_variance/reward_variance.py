"""STARPO-S style filters: keep the prompt groups whose rewards vary the most."""

from collections import defaultdict

import numpy as np
import torch
from verl import DataProto

from vagen.training.filters._common.registry import register_filter


def group_reward_variances(data_proto: DataProto, ddof: int = 0) -> tuple[dict, dict]:
    """Per group (``group_idx``, else ``uid``): the variance of its episodes' total rewards,
    and the row indices belonging to it. An episode is the rows sharing an ``episode_id``,
    or a single row when that column is absent; a padding copy of an (episode, turn) row
    is counted once. A single-episode group has variance 0."""
    scores = data_proto.batch["token_level_scores"]
    nt = data_proto.non_tensor_batch
    groups = nt["group_idx"] if "group_idx" in nt else nt["uid"]
    episodes, turns = nt.get("episode_id"), nt.get("turn_idx")
    if isinstance(scores, torch.Tensor):
        totals = scores.sum(dim=-1).detach().cpu().numpy()
    else:
        totals = np.asarray(scores).sum(axis=-1)

    rewards, indices, seen = defaultdict(lambda: defaultdict(float)), defaultdict(list), set()
    for i, (gid, reward) in enumerate(zip(groups, totals)):
        indices[str(gid)].append(i)
        eid = i if episodes is None else str(episodes[i])
        if turns is not None:
            if (eid, turns[i]) in seen:
                continue
            seen.add((eid, turns[i]))
        rewards[str(gid)][eid] += float(reward)
    variances = {
        gid: float(np.var(list(r.values()), ddof=ddof)) if len(r) > 1 else 0.0
        for gid, r in rewards.items()
    }
    return variances, indices


def _keep_groups(data_proto: DataProto, indices: dict, groups) -> DataProto:
    return data_proto.select_idxs(sorted(i for gid in groups for i in indices[gid]))


def _original_metrics(metrics: dict, variances: dict, original_size: int) -> None:
    values = list(variances.values())
    metrics["filter/train/original/mean_variance"] = float(np.mean(values))
    metrics["filter/train/original/min_variance"] = float(np.min(values))
    metrics["filter/train/original/max_variance"] = float(np.max(values))
    metrics["filter/train/original/batch_size"] = original_size


@register_filter("reward_variance")
def reward_variance_filter(data_proto: DataProto, metrics, **kwargs) -> tuple[DataProto, dict]:
    """Keep the ``ceil(topk * n_groups)`` groups (at least one) with the highest variance.

    kwargs: ``topk`` (default 0.2), ``ddof`` (default 0).
    """
    variances, indices = group_reward_variances(data_proto, kwargs.get("ddof", 0))
    num_keep = max(1, int(np.ceil(len(variances) * kwargs.get("topk", 0.2))))
    ranked = sorted(variances.items(), key=lambda x: x[1], reverse=True)
    top_groups = set(gid for gid, _ in ranked[:num_keep])
    filtered = _keep_groups(data_proto, indices, top_groups)

    if metrics is not None:
        kept = [variances[gid] for gid in top_groups]
        metrics["filter/train/topk/mean_variance"] = float(np.mean(kept))
        metrics["filter/train/topk/min_variance"] = float(np.min(kept))
        metrics["filter/train/topk/max_variance"] = float(np.max(kept))
        _original_metrics(metrics, variances, len(data_proto))
    return filtered, metrics


@register_filter("reward_variance_top_p")
def reward_variance_top_p_filter(data_proto: DataProto, metrics, **kwargs) -> tuple[DataProto, dict]:
    """Keep groups in descending variance until they hold ``top_p`` of the total variance.

    Advantages of the kept rows are scaled by ``sqrt(selected_groups / total_groups)`` to
    account for the smaller batch. kwargs: ``top_p`` (default 0.9), ``ddof`` (default 0).
    """
    variances, indices = group_reward_variances(data_proto, kwargs.get("ddof", 0))
    total_variance = sum(variances.values())
    if total_variance <= 0:
        return data_proto, metrics  # no signal anywhere: keep everything

    ranked = sorted(variances.items(), key=lambda x: x[1], reverse=True)
    target_variance = kwargs.get("top_p", 0.9) * total_variance
    cumulative_variance = 0.0
    top_groups = set()
    for gid, var in ranked:
        if cumulative_variance >= target_variance:
            break
        top_groups.add(gid)
        cumulative_variance += var
    if not top_groups and ranked:
        top_groups.add(ranked[0][0])

    num_total, num_selected = len(variances), len(top_groups)
    loss_scale = np.sqrt(num_selected / num_total) if num_total > 0 else 1.0
    filtered = _keep_groups(data_proto, indices, top_groups)
    if "advantages" in filtered.batch:
        filtered.batch["advantages"] = filtered.batch["advantages"] * loss_scale

    if metrics is not None:
        kept = [variances[gid] for gid in top_groups]
        metrics["filter/train/top_p/mean_variance"] = float(np.mean(kept)) if kept else 0.0
        metrics["filter/train/top_p/min_variance"] = float(np.min(kept)) if kept else 0.0
        metrics["filter/train/top_p/max_variance"] = float(np.max(kept)) if kept else 0.0
        metrics["filter/train/top_p/cumulative_variance_ratio"] = cumulative_variance / total_variance
        metrics["filter/train/top_p/num_selected_groups"] = num_selected
        metrics["filter/train/top_p/num_total_groups"] = num_total
        metrics["filter/train/top_p/loss_scale"] = loss_scale
        _original_metrics(metrics, variances, len(data_proto))
        metrics["filter/train/filtered/batch_size"] = len(filtered)
    return filtered, metrics
