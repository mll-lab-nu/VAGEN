---
title: Home
template: home.html
hide:
  - toc
---

## Environments

Five built-in environments share one interface, from grid puzzles to robot manipulation.

<ul class="vg-envs" markdown>
<li markdown>![Sokoban room with a player, a box and a target](assets/images/env-sokoban.webp)**[Sokoban](reference/environments.md#sokoban)** Push the box onto the target.</li>
<li markdown>![FrozenLake grid with holes and a gift](assets/images/env-frozenlake.webp)**[FrozenLake](reference/environments.md#frozenlake)** Reach the gift, avoid the holes.</li>
<li markdown>![First-person view of a dining room](assets/images/env-navigation.webp)**[Navigation](reference/environments.md#navigation)** Find an object in an AI2-THOR room.</li>
<li markdown>![Robot arm behind a stack of three cubes](assets/images/env-primitiveskill.webp)**[PrimitiveSkill](reference/environments.md#primitiveskill)** Control a ManiSkill robot arm.</li>
<li markdown>![First-person view of a room with a few objects](assets/images/env-spatialgym.webp)**[SpatialGym](reference/environments.md#spatialgym)** Explore rooms, then answer spatial questions.</li>
</ul>

## Choose where to start

<div class="grid cards" markdown>

-   [Train your first agent](get-started/quickstart.md)

    Train Qwen2.5-VL-3B on Sokoban, watch it in W&B, and evaluate the checkpoint.

    Needs 4 GPUs by default, and a W&B account.

-   [Reward the world model](guides/state-reward.md)

    Score `<perception>` and `<prediction>` with an LLM judge or an exact parser.

    Needs Sokoban, FrozenLake, or an environment that declares a spec.

-   [Evaluate a model](guides/evaluation.md)

    Run a trained checkpoint, an open-weight model, or a hosted API.

    Needs an OpenAI-compatible endpoint; the scripts can start a local one.

-   [Add your own environment](customize/environment.md)

    Subclass `GymImageEnv`, register it, and use it for training and evaluation.

    Needs one Python class and one registry entry.

</div>

## How it works

The harness plays each episode and decides what the model sees. The estimator turns the
episode's rewards into credit for each token. You can replace either one with a single
override. The [Overview](concepts/overview.md) follows the data step by step.

<div class="vg-loop" tabindex="0" role="group" aria-label="Diagram of the VAGEN training loop">
--8<-- "loop.svg"
</div>

VAGEN is built on the [verl](https://github.com/volcengine/verl) 0.9 agent loop. Training and
evaluation run the same episode loop.

## What is supported

| Component | Supported |
|---|---|
| [Model families](guides/models.md) | Qwen2.5-VL, Qwen3-VL, Qwen3.5 (including native thinking), InternVL3.5, GLM-4.6V-Flash |
| Rollout engines | SGLang (default), vLLM |
| [Context policies](concepts/context-policies.md) | `concat`, `no_concat`, `compact`, or your own harness |
| [Advantage estimators](concepts/advantage-estimators.md) | `default_gae`, `turn_level_gae`, `token_level_gae`, `bi_level_gae`, `trajectory_grpo`, and verl's per-row estimators |

## Run it

<div class="vg-run" markdown>

```bash
conda create -n vagen python=3.12 -y
conda activate vagen
git clone https://github.com/mll-lab-nu/VAGEN.git
cd VAGEN
bash scripts/install.sh

wandb login
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
```

<div markdown>

Training
:   401 steps of 128 Sokoban episodes, up to 5 turns each.

Validation
:   Test and dev splits before training and every 20 steps.

Result
:   The actor with the best dev reward, saved as `best_actor`.

[Installation](get-started/installation.md) covers vLLM and other setups.

</div>

</div>

## Cite VAGEN

The paper appeared at NeurIPS 2025. See also the [project website](https://vagen-ai.github.io/)
and the [VAGEN-Legacy documentation](https://vagen.readthedocs.io/en/vagen-legacy/) for the
previous full-featured release.

```bibtex
@inproceedings{wang2025vagen,
  title={VAGEN: Reinforcing World Model Reasoning for Multi-Turn VLM Agents},
  author={Kangrui Wang and Pingyue Zhang and Zihan Wang and Yaning Gao and Linjie Li and Qineng Wang and Hanyang Chen and Chi Wan and Yiping Lu and Zhengyuan Yang and Lijuan Wang and Ranjay Krishna and Jiajun Wu and Li Fei-Fei and Yejin Choi and Manling Li},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://arxiv.org/abs/2510.16907}
}
```
