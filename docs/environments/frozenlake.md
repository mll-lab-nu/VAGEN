# FrozenLake

<p class="vg-summary">Walk to the gift without stepping into a hole.</p>

Actions `Left`, `Down`, `Right`, `Up`. Source: `vagen/envs/frozenlake/frozenlake_env.py`. The shipped splits use a 4 by 4 grid and 5 turns, as images
or as text.

!!! note "State reward needs `prompt_format: wm`"
    FrozenLake defaults to `free_think`. Set `prompt_format: wm` explicitly for
    [state reward](../guides/state-reward.md); the shipped `*_sr.yaml` files do.

## Train

| Script in `examples/train/frozenlake/` | What it trains |
|---|---|
| `train_default_gae_qwen25vl3b.sh` | PPO with `default_gae`, from images |
| `train_grpo_qwen25vl3b_vision.sh` | [GRPO](../recipes/grpo.md) from images |
| `train_grpo_qwen25vl3b_text.sh` | GRPO from text |
| `train_bi_level_gae_sr_qwen25vl3b.sh` | [Bi-level GAE](../recipes/bi-level-gae.md) with state reward |
| `train_ppo_no_concat_lora_qwen25vl3b.sh` | PPO with LoRA and [`no_concat`](../recipes/long-episodes.md) context |

The two GRPO scripts also have a `_filtertopp_` version, which drops the prompt groups with little reward variance.

```bash
bash examples/train/frozenlake/train_default_gae_qwen25vl3b.sh
```

## Evaluate

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
  bash examples/evaluate/frozenlake/sglang/eval_qwen25_vl_3b.sh
```

The shipped config plays 128 maps, 5 turns each. [Evaluation](../guides/evaluation.md) covers vLLM, hosted models and your own checkpoints.

## Config keys

These go under `envs[].config`, next to the [common keys](index.md#common-config-keys).

| Key | Default | Description |
|---|---|---|
| `size` | `4` | Grid is `size` by `size`. |
| `p` | `0.8` | Probability a generated tile is frozen rather than a hole. |
| `desc` | `null` | Fixed map as a list of strings; `null` generates one per seed. |
| `is_slippery` | `false` | Gym's slippery dynamics (and the matching system-prompt rule). |
| `slip_prob` | `0.0` | Extra VAGEN slip: with this probability a move goes perpendicular. Applied independently of `is_slippery`. |
