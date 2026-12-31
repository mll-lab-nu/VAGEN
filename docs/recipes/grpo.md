# GRPO

<p class="vg-summary">Compare several rollouts of the same prompt. No critic.</p>

GRPO plays each prompt several times and scores every episode against its group. The scripts
use verl's `grpo`, which works per row and therefore needs `concat` context.

| Setting | Value in the scripts |
|---|---|
| `algorithm.adv_estimator` | `grpo` |
| `data.train_batch_size` | `32` prompts a step (`16` for Qwen3-0.6B) |
| `actor_rollout_ref.rollout.n` | `8` rollouts per prompt (`4` for Qwen3-0.6B) |
| `trainer.n_gpus_per_node` | `4` on Sokoban, `2` on FrozenLake, `8` on SpatialGym |

## Run

```bash
bash examples/train/sokoban/train_grpo_qwen25vl3b.sh
```

The smallest run trains Qwen3-0.6B on text Sokoban with LoRA, on one GPU:

```bash
bash examples/train/sokoban/train_grpo_qwen3_06b_lora_topp_filter_text.sh
```

## Change it

- With `no_concat` or `compact` context an episode is several rows. Use
  `algorithm.adv_estimator=trajectory_grpo`, which joins them first.
- To skip prompts whose rollouts all score alike, turn on a
  [filter](../guides/training.md#filtering-training-batches) with `filter.enable=true`.
