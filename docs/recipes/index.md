# Recipes

A recipe is a launch script that joins three things: an environment, a model, and a way to
train it. Run any of them from the repository root, and append Hydra overrides to change it:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh trainer.total_training_steps=100
```

| Kind | What it changes | Recipes |
|---|---|---|
| [Algorithm](#algorithms) | How reward becomes credit | [PPO](ppo.md), [GRPO](grpo.md), [Bi-level GAE](bi-level-gae.md) |
| [Reward and context](#reward-and-context) | What is rewarded, and what the model sees | [State reward](../guides/state-reward.md), [Long episodes](long-episodes.md) |
| [Model](#models) | The model family | [Model families](../guides/models.md) |

Every script trains for 401 steps. Unless a table says otherwise, the model is
Qwen2.5-VL-3B and the context policy is `concat`.

## Algorithms

| Environment | PPO (`default_gae`) | GRPO | Bi-level GAE |
|---|---|---|---|
| [Sokoban](../environments/sokoban.md) | `train_default_gae_qwen25vl3b.sh` | `train_grpo_qwen25vl3b.sh`, `train_grpo_qwen25vl3b_filter.sh` | `train_bi_level_gae_sr_qwen25vl3b.sh` |
| [FrozenLake](../environments/frozenlake.md) | `train_default_gae_qwen25vl3b.sh` | `train_grpo_qwen25vl3b_vision.sh`, `train_grpo_qwen25vl3b_text.sh`, and a `_filtertopp_` version of each | `train_bi_level_gae_sr_qwen25vl3b.sh` |
| [Navigation](../environments/navigation.md) | `train_default_gae_qwen25vl7b.sh`, `train_ppo_qwen25vl7b_base_common.sh`, `train_ppo_qwen25vl7b_long_horizon.sh` | | |
| [PrimitiveSkill](../environments/primitive-skill.md) | `train_default_gae_qwen25vl3b.sh` | | |
| [SpatialGym](../environments/spatial-gym.md) | `train_default_gae_qwen25vl3b.sh`, `train_default_gae_qwen25vl7b.sh` | `train_grpo_qwen25vl3b.sh`, `train_grpo_qwen25vl7b.sh` | |

Each script is in `examples/train/<env>/`.

## Reward and context

| Script | What it does |
|---|---|
| `sokoban/train_default_gae_sr_qwen25vl3b.sh` | State reward, scored by an LLM judge that the script starts |
| `sokoban/train_bi_level_gae_sr_qwen25vl3b.sh`, `frozenlake/train_bi_level_gae_sr_qwen25vl3b.sh` | State reward, scored exactly, with bi-level GAE |
| `sokoban/train_default_gae_compact_qwen25vl3b.sh` | `compact` context |
| `sokoban/train_ppo_no_concat_qwen25vl3b.sh` | `no_concat` context |
| `frozenlake/train_ppo_no_concat_lora_qwen25vl3b.sh` | `no_concat` context, with LoRA |

## Models

There is a Sokoban script for each model family, from Qwen3-0.6B on text to GLM-4.6V-Flash.
[Model families](../guides/models.md#shipped-launchers) lists them with their prompt formats.
