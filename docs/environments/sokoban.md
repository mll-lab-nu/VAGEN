# Sokoban

<p class="vg-summary">Push every box onto a target. One wrong push can make the room unsolvable.</p>

Actions `Up`, `Down`, `Left`, `Right`. Source: `vagen/envs/sokoban/sokoban_env.py`. The agent sees the room as an image or as text, and may answer with up to three moves a turn.
The shipped splits play 5 turns on rooms that can be solved in 1 to 5 moves.

## Train

| Script in `examples/train/sokoban/` | What it trains |
|---|---|
| `train_default_gae_qwen25vl3b.sh` | PPO with `default_gae`; the [quickstart](../get-started/quickstart.md) run |
| `train_grpo_qwen25vl3b.sh` | [GRPO](../recipes/grpo.md), 8 rollouts per prompt |
| `train_bi_level_gae_sr_qwen25vl3b.sh` | [Bi-level GAE](../recipes/bi-level-gae.md) with state reward |
| `train_default_gae_compact_qwen25vl3b.sh` | [`compact`](../recipes/long-episodes.md) context |

Sokoban has the most scripts, including one for each [model family](../guides/models.md). [All recipes](../recipes/index.md) lists them.

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
```

## Evaluate

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
  bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh
```

The shipped config plays 128 rooms, 5 turns each. [Evaluation](../guides/evaluation.md) covers vLLM, hosted models and your own checkpoints.

## Config keys

These go under `envs[].config`, next to the [common keys](index.md#common-config-keys).

| Key | Default | Description |
|---|---|---|
| `dim_room` | `[6, 6]` | Room height and width. |
| `num_boxes` | `1` | Boxes per room. |
| `max_steps` | `100` | Primitive moves before the game ends. Episode length is `max_turns`. |
| `min_solution_steps` | `null` | `[min, max]` shortest-solution length; reset retries until a room fits. |
| `map_partition` | `null` | `train`, `eval` or `null`; holds out room layouts (see below). |
| `prompt_examples` | `null` | Example set for `wm`/`wm_think`: `current` or `balanced`. |

`map_partition` hashes each generated layout into `map_partition_modulus` (default `4`)
buckets: `eval` accepts only bucket `map_partition_eval_bucket` (default `0`), `train` every
other bucket. Shipped train splits use `map_partition: train` with seeds `[1, 10000, 1]`; dev
and test splits use `eval` with disjoint seeds. `examples/train/sokoban/seeds.yaml` holds 256
fixed test seeds already solvable in 1-5 steps; reference them from a YAML in that directory with `seed_list: seeds.yaml:test`.
