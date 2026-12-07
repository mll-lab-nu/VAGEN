"""Reward-variance filters and metric measure episodes, not rows."""

import numpy as np
import pytest
import torch
from verl import DataProto

from vagen.training.filters import FILTER_REGISTRY
from vagen.training.filters.reward_variance.reward_variance import group_reward_variances
from vagen.training.metrics.episode.episode import reward_variance


def _batch(groups, totals, episodes=None, turns=None):
    scores = torch.zeros(len(totals), 3)
    scores[:, -1] = torch.tensor(totals)
    non_tensors = {"group_idx": np.array(groups, dtype=object)}
    if episodes is not None:
        non_tensors["episode_id"] = np.array(episodes, dtype=object)
    if turns is not None:
        non_tensors["turn_idx"] = np.array(turns)
    return DataProto.from_dict(tensors={"token_level_scores": scores}, non_tensors=non_tensors)


def test_an_episode_split_across_rows_is_one_sample():
    """Two episodes that both scored 1, one of them split into three rows."""
    data = _batch(["g"] * 4, [0.0, 0.0, 1.0, 1.0], episodes=["a", "a", "a", "b"])
    variances, indices = group_reward_variances(data)
    assert variances == {"g": 0.0}
    assert indices == {"g": [0, 1, 2, 3]}
    assert reward_variance(data) == 0.0


def test_without_episode_id_each_row_is_an_episode():
    data = _batch(["g"] * 2, [0.0, 1.0])
    assert group_reward_variances(data)[0] == {"g": pytest.approx(0.25)}


def test_a_padding_copy_of_a_row_is_counted_once():
    """Splitting harnesses pad the batch by repeating rows before advantage."""
    data = _batch(["g"] * 3, [1.0, 1.0, 1.0], episodes=["a", "b", "a"], turns=[0, 0, 0])
    variances, indices = group_reward_variances(data)
    assert variances == {"g": 0.0}
    assert indices == {"g": [0, 1, 2]}


def test_the_filter_ranks_groups_by_episode_variance_and_keeps_whole_episodes():
    # Group "split": identical episodes, row-split -> per-row variance 0.25, true 0.
    # Group "real": episodes scoring 0 and 0.6 (the latter over two rows) -> variance 0.09.
    data = _batch(
        ["split", "split", "split", "real", "real", "real"],
        [0.0, 1.0, 1.0, 0.0, 0.2, 0.4],
        episodes=["s1", "s1", "s2", "r1", "r2", "r2"],
        turns=[0, 1, 0, 0, 0, 1],
    )
    kept, _ = FILTER_REGISTRY["reward_variance"](data, None, topk=0.5)
    assert list(kept.non_tensor_batch["episode_id"]) == ["r1", "r2", "r2"]
