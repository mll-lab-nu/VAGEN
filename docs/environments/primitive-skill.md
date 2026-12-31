# PrimitiveSkill

<p class="vg-summary">Move objects on a table with a ManiSkill robot arm.</p>

The agent calls three primitives: `pick(x, y, z)`, `place(x, y, z)` and
`push(x1, y1, z1, x2, y2, z2)`. The shipped splits allow 3 turns, with up to 2 actions each. Source:
`vagen/envs/primitive_skill/primitive_skill_env.py`.

## Start the server

ManiSkill runs in its own process. Start it before you train or evaluate:

```bash
pip install "mani_skill<=3.0.0b22" gymnasium "numpy<=2.2"
python -m mani_skill.utils.download_asset partnet_mobility_cabinet
python -m mani_skill.utils.download_asset ycb
python -m vagen.envs.primitive_skill.serve   # serves on :8000
```

Server options (`--devices`, `--port`, `--max_envs_per_gpu`) are in
`vagen/envs/primitive_skill/README.md`. The dataset YAML points at it with `base_urls`; see
[Remote environments](remote.md).

## Train

| Script in `examples/train/primitive_skill/` | What it trains |
|---|---|
| `train_default_gae_qwen25vl3b.sh` | PPO on all four tasks |

It runs on 4 GPUs by default. The four tasks are `AlignTwoCube`, `PlaceTwoCube`, `StackThreeCube`
and `PutAppleInDrawer`.

```bash
bash examples/train/primitive_skill/train_default_gae_qwen25vl3b.sh
```

## Evaluate

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
  bash examples/evaluate/primitive_skill/sglang/eval_qwen25_vl_3b.sh
```

The shipped config plays 16 episodes of each task. [Evaluation](../guides/evaluation.md) covers vLLM, hosted models and your own checkpoints.

## Config keys

These go under `envs[].config`, next to the [common keys](index.md#common-config-keys).

| Key | Default | Description |
|---|---|---|
| `env_id` | `AlignTwoCube` | Task: `AlignTwoCube`, `PlaceTwoCube`, `StackThreeCube` or `PutAppleInDrawer`. |
