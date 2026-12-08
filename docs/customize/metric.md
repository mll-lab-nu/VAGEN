# Custom metric

A metric is a function that reads each training batch and returns numbers to log. Every
registered metric runs once per training step, and its values appear in W&B under
`custom_metrics/train/`.

## Built-in metrics

| Name | Returns | Logged as |
|---|---|---|
| `episode_score` | Total reward per episode: min, max, mean | `custom_metrics/train/episode_score/{min,max,mean}` |
| `episode_turns` | Environment turns per episode: min, max, mean | `custom_metrics/train/episode_turns/{min,max,mean}` |
| `reward_variance` | Mean over prompt groups of the within-group variance of episode reward | `custom_metrics/train/reward_variance` |

All three sum or deduplicate the rows that share an `episode_id`, so they mean the same
thing under every context policy. verl's per-row metrics do not; see
[Troubleshooting](../reference/troubleshooting.md#row-level-reward-metrics-look-far-too-low-under-no_concat-or-compact).

## The metric contract

```python
def my_metric(data: DataProto) -> float | dict[str, float]: ...
```

- The trainer calls `fn(data)` with the batch only. Any other parameter must have a
  default; the config cannot pass arguments.
- Return a float to log `custom_metrics/train/<name>`, or a dict to log
  `custom_metrics/train/<name>/<key>` for each key.
- An exception does not stop training. The step logs `custom_metrics/train/_failed/<name> = 1.0`
  and prints the error.

### What the batch contains

Metrics run on the full batch, before any [filter](filter.md). Under both trainers it holds:

| Field | Description |
|---|---|
| `data.batch["token_level_scores"]` | Per-token reward; `.sum(-1)` is the row's reward |
| `data.batch["response_mask"]` | 1 on tokens the model wrote, 0 on observations and padding |
| `data.non_tensor_batch["episode_id"]` | Episode identity; one row per episode under `concat`, several under `no_concat` and `compact` |
| `data.non_tensor_batch["group_idx"]` | Prompt group; the `rollout.n` episodes of one prompt share it |
| `data.non_tensor_batch["turn_idx"]`, `["episode_turns"]` | Conversation index within the episode; the episode's turn count |

The default V0 trainer also passes verl's training fields, such as `advantages`, `returns`,
and `old_log_probs`. Under [async training](../guides/async-training.md) (V1) only the
fields above exist, so a metric that reads anything else fails there.

## Write a metric

This metric logs the tokens the model wrote per episode. Summing rows per `episode_id`
keeps it correct under every context policy:

```python title="vagen/training/metrics/my_metrics.py"
from collections import defaultdict

from verl import DataProto

from vagen.training.metrics import register_metric


@register_metric("model_tokens")
def model_tokens(data: DataProto) -> dict[str, float]:
    per_row = data.batch["response_mask"].sum(dim=-1).tolist()
    per_episode = defaultdict(float)
    for eid, n in zip(data.non_tensor_batch["episode_id"], per_row):
        per_episode[str(eid)] += n
    tokens = list(per_episode.values())
    return {"mean": sum(tokens) / len(tokens), "max": max(tokens)}
```

This logs `custom_metrics/train/model_tokens/mean` and `custom_metrics/train/model_tokens/max`.

## Enable it

There is no config switch: every registered metric runs. Register yours by importing the
module at the end of `vagen/training/metrics/__init__.py`, which the trainer imports.
(`actor_rollout_ref.model.external_lib` does not help: metrics run in the trainer process,
not the workers.)

```python title="vagen/training/metrics/__init__.py"
from vagen.training.metrics import my_metrics  # noqa: E402,F401
```
