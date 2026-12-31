# Navigation

<p class="vg-summary">Follow an instruction to an object in an AI2-THOR home, from first-person images.</p>

Actions `move_forward`, `move_backward`, `move_right`, `move_left`, `turn_right`, `turn_left`,
`look_up`, `look_down`. The shipped splits allow 10 turns, with up to 5 actions each. Source:
`vagen/envs/navigation/navigation_env.py`.

## Start the server

AI2-THOR runs in its own process. Start it before you train or evaluate:

```bash
pip install ai2thor   # needs a GPU with cloud rendering; may need libvulkan1
python -m vagen.envs.navigation.pre_download_scenes
python -m vagen.envs.navigation.serve        # serves on :8000
```

Server options (`--devices`, `--port`, `--max_envs`) are in
`vagen/envs/navigation/README.md`. The dataset YAML points at it with `base_urls`; see
[Remote environments](remote.md).

## Train

| Script in `examples/train/navigation/` | What it trains |
|---|---|
| `train_default_gae_qwen25vl7b.sh` | PPO on the 1,200 `base_train` tasks |
| `train_ppo_qwen25vl7b_base_common.sh` | PPO on `base_train` and `common_sense_train` |
| `train_ppo_qwen25vl7b_long_horizon.sh` | PPO on `long_horizon_train` |

All three train Qwen2.5-VL-7B, on 8 GPUs by default. They validate on test only and keep no best
actor, because there is no separate dev split.

```bash
bash examples/train/navigation/train_default_gae_qwen25vl7b.sh
```

## Evaluate

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
  bash examples/evaluate/navigation/sglang/eval_qwen25_vl_7b.sh
```

The shipped config plays 60 tasks from each of `base`, `common_sense` and `long_horizon`. [Evaluation](../guides/evaluation.md) covers vLLM, hosted models and your own checkpoints.

## Config keys

These go under `envs[].config`, next to the [common keys](index.md#common-config-keys).

| Key | Default | Description |
|---|---|---|
| `eval_set` | `base` | `base`, `common_sense`, `complex_instruction`, `visual_appearance`, `long_horizon`, or `base_train`, `common_sense_train`, `long_horizon_train`. The seed indexes tasks modulo the set size. |
| `per_turn_format_reward` | `0.01` | Per well-formed turn that executes an action. |
| `max_steps` | `30` | Primitive moves before the episode ends. |
| `success_threshold` | `1.0` | Distance (meters) that counts as reaching the goal. |
| `resolution`, `fov` | `255`, `100` | Frame size in pixels and camera field of view. |
| `multiview` | `false` | Add a top-down map camera to each observation. |
| `step_length` | `0.3` | Meters per move. |
| `example_count` | `0` | Worked examples in the system prompt. |
