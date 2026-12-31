# SpatialGym

<p class="vg-summary">Look around a room, then answer questions about where things are.</p>

The rooms and questions come from the
[Theory of Space](https://github.com/mll-lab-nu/Theory-of-Space) framework. Source:
`vagen/envs/spatial_gym/env_config.py`. The seed indexes a downloaded run
(`run{seed:02d}` under `data_dir`), so the seed range cannot exceed the runs you downloaded.

## Get the data

```bash
hf download yw12356/spatial_gym_dataset --repo-type dataset \
  --local-dir vagen/envs/spatial_gym/room_data
pip install -r vagen/envs/spatial_gym/requirements.txt
```

## Train

| Script in `examples/train/spatial_gym/` | What it trains |
|---|---|
| `train_default_gae_qwen25vl3b.sh` | PPO, Qwen2.5-VL-3B |
| `train_default_gae_qwen25vl7b.sh` | PPO, Qwen2.5-VL-7B |
| `train_grpo_qwen25vl3b.sh` | [GRPO](../recipes/grpo.md), Qwen2.5-VL-3B |
| `train_grpo_qwen25vl7b.sh` | GRPO, Qwen2.5-VL-7B |

They run on 8 GPUs by default. Training uses rooms 0 to 15 and validation rooms 16 to 19, so a
validation score rests on four episodes.

```bash
bash examples/train/spatial_gym/train_default_gae_qwen25vl3b.sh
```

## Evaluate

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
  bash examples/evaluate/spatial_gym/sglang/eval_qwen25_vl_3b.sh
```

 [Evaluation](../guides/evaluation.md) covers vLLM, hosted models and your own checkpoints.

## Config keys

These go under `envs[].config`, next to the [common keys](index.md#common-config-keys).

| Key | Default | Description |
|---|---|---|
| `exp_type` | `passive` | `passive` or `active`. |
| `max_exp_steps` | `20` | Exploration turns; keep `max_turns` at least one higher. |
| `data_dir` | `vagen/envs/spatial_gym/room_data/` | Dataset root; a relative path resolves against the VAGEN checkout, e.g. `vagen/envs/spatial_gym/room_data/1-room`. |
| `eval_tasks` | `[{task_type: rot, task_kwargs: {}}]` | Questions asked after exploration; valid `task_type` values are the short names in `vagen/envs/spatial_gym/evaluation/task_types.py`. |
| `prompt_config.enable_think` | `true` | `free_think` when true, answer-only when false. |
