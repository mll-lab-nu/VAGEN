# Async training

By default VAGEN trains with verl's synchronous trainer (V0): each step waits for every
episode in the batch. `trainer.use_v1=true` selects verl V1's `colocate_async` trainer
instead: rollouts keep running in the background, and a step starts as soon as enough prompt
groups have finished. Episode loop, harnesses, environments and estimators are the same.

## When to use it

Use async training when episode lengths vary widely and the slowest episodes stall each
step. Keep V0 when you need bit-reproducible runs or a custom filter.

| | V0 (default) | V1 `colocate_async` |
|---|---|---|
| Step waits for | Every episode in the batch | Enough finished prompt groups |
| `full_determinism` | Supported (on by default) | Refused at startup |
| Data staleness | On-policy | Bounded by `max_inflight_steps` |
| Filters | Built-in and custom | Built-in only |

## Enable it

Append two overrides to any training script; `trainer.use_v1=false` switches back:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    trainer.use_v1=true full_determinism=False
```

The entrypoint configures TransferQueue, `free_cache_engine` and the V1 agent loop manager
for you. V1 needs `TransferQueue>=0.1.9`, which the install scripts provide.

| Key | Default | Description |
|---|---|---|
| `trainer.v1.trainer_mode` | `colocate_async` | The only mode VAGEN supports. |
| `trainer.v1.colocate_async.num_warmup_batches` | `1` | Batches submitted before the training loop starts. |
| `trainer.v1.colocate_async.max_inflight_steps` | `2` | Policy versions a group may span; `0` disables the bound. |

## Bound staleness with `max_inflight_steps`

A group submitted at step `s` may be trained up to step `s + max_inflight_steps - 1`; with
the default `2`, at `s` or `s + 1`. Running groups older than that are cancelled at the start
of a step and replaced by a new prompt. Finished groups are held to the same bound because
the entrypoint lowers verl's `trainer.v1.sampler.max_off_policy_threshold` (default `8`) to
`max_inflight_steps`. Validation episodes are never cancelled.

With the bound on, `trainer.v1.sampler.max_off_policy_strategy=wait` is refused at startup;
set `max_inflight_steps=0` to use it.

## Filters and metrics under V1

The built-in `reward_variance` and `reward_variance_top_p` filters work with the same
`filter.*` overrides as V0 (see [Training](training.md#filtering-training-batches)),
including the advantage scaling. Any other `filter.name` fails at the first step; write a
custom V1 filter as a replay-buffer sampler (`trainer.v1.sampler.custom_sampler.path` and
`.name`). Custom metrics run on the unfiltered rows with a reduced set of columns; see
[Custom metric](../customize/metric.md#what-the-batch-contains).

## Limitations

- **No full determinism.** Episodes finish out of order and prompt ids are random.
- **Whole-group failure.** If any episode of a prompt group raises an error or produces no
  rows, the whole group is replaced, including its successful siblings under GRPO.
- **Best-actor saves pause rollouts.** When a validation sets a new best, rollout replicas
  are aborted and put to sleep for the save, then resumed.
