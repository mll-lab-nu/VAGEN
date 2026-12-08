# Custom filter

A filter drops part of each training batch after advantages are computed and before the
actor and critic updates. Write one when you want to train only on the groups that carry
signal, for example groups whose episodes disagree. The built-in `reward_variance` filters
and how to enable them are in [Training](../guides/training.md#filtering-training-batches).

## Write a filter

A filter is a function registered under a unique name with `@register_filter`:

```python
def my_filter(data_proto: DataProto, metrics: dict, **kwargs) -> tuple[DataProto, dict]: ...
```

- `data_proto` is the training batch, one row per conversation, with the fields listed in
  [Custom metric](metric.md#what-the-batch-contains) plus `batch["advantages"]`.
- `metrics` is the step's metrics dict; add keys to log them.
- `**kwargs` is `filter.filter_kwargs`. Read keys with defaults: unknown keys pass through
  without an error.

Return `(data_proto.select_idxs(indices), metrics)`. Keep or drop whole groups, or at least
whole episodes: under `no_concat` and `compact` one episode spans several rows.

This example drops the groups whose episodes all earned the same reward. It reuses the
helper the built-in filters use, which sums rewards per episode before taking the variance:

```python title="vagen/training/filters/nonzero_variance.py"
from verl import DataProto

from vagen.training.filters import register_filter
from vagen.training.filters.reward_variance.reward_variance import group_reward_variances


@register_filter("nonzero_variance")
def nonzero_variance_filter(data_proto: DataProto, metrics: dict, **kwargs) -> tuple[DataProto, dict]:
    eps = kwargs.get("eps", 1e-6)
    # group id -> episode-reward variance, and group id -> row indices
    variances, indices = group_reward_variances(data_proto)
    keep_groups = [gid for gid, var in variances.items() if var > eps]
    if metrics is not None:
        metrics["filter/train/nonzero_variance/kept_group_ratio"] = len(keep_groups) / max(1, len(variances))
    if not keep_groups:  # never hand the trainer an empty batch
        return data_proto, metrics
    keep = sorted(i for gid in keep_groups for i in indices[gid])
    return data_proto.select_idxs(keep), metrics
```

Register it by importing the module at the end of `vagen/training/filters/__init__.py`,
which the trainer imports. (`actor_rollout_ref.model.external_lib` does not help here: verl
imports it in the workers, and filters run in the trainer process.)

```python title="vagen/training/filters/__init__.py"
from vagen.training.filters import nonzero_variance  # noqa: E402,F401
```

## Enable it

`filter.filter_kwargs` ships with only `top_p`, so add new keys with `+`:

```bash
bash examples/train/sokoban/train_grpo_qwen25vl3b.sh \
    filter.enable=true filter.name=nonzero_variance +filter.filter_kwargs.eps=1e-4
```

Groups need more than one episode (`actor_rollout_ref.rollout.n > 1`). You need not keep a
particular row count: the trainer pads the filtered batch with rows that carry no gradient.

## Under async training

The V1 `colocate_async` trainer accepts only the two built-in filters; any other
`filter.name` fails at the first step. Implement a V1 filter as a verl replay-buffer
sampler (`trainer.v1.sampler.custom_sampler.path` and `.name`). See
[Async training](../guides/async-training.md#filters-and-metrics-under-v1).
