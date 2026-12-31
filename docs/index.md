---
title: Overview
---

<div class="vg-hero" markdown>
<div class="vg-hero-text" markdown>

# VAGEN

<p class="vg-tagline">VLM agents that learn over many turns.</p>
<p class="vg-lede">Reinforcement learning for vision-language agents, with rewards for acting and for understanding.</p>

</div>
<div class="vg-tasks" markdown>
![Frames from the five environments: kitchens and rooms, a robot arm, Sokoban and FrozenLake](assets/images/environments.webp)
</div>
</div>

VAGEN trains a **vision-language model (VLM)** by letting it act: it looks, answers, and sees what
happened, turn after turn. You pick the environment, the reward and the context in one launch
script.

<div class="vg-section" markdown>

## What you can train

<div class="grid cards" markdown>

-   **Task success**

    Reward the agent for solving the task, with or without a critic.

    [PPO](recipes/ppo.md) · [GRPO](recipes/grpo.md)

    <span class="vg-needs">Needs 1 to 8 GPUs, 4 for the quickstart</span>

-   **World-model reasoning**

    Also reward it for saying correctly what is there, and what comes next.

    [State reward](guides/state-reward.md) · [Bi-level GAE](recipes/bi-level-gae.md)

    <span class="vg-needs">Ready to use on Sokoban and FrozenLake</span>

-   **Long episodes**

    Let the agent summarize earlier turns, or see only the latest one.

    [Long episodes](recipes/long-episodes.md) · [Context policies](concepts/context-policies.md)

    <span class="vg-needs">One override on any PPO script</span>

-   **… and your own**

    Bring a task, or change how the agent sees an episode.

    [Add an environment](customize/environment.md) · [Add a harness](customize/harness.md)

    <span class="vg-needs">Needs one Python class and one registry entry</span>

</div>

[All recipes](recipes/index.md) lists every launch script.

</div>

<div class="vg-section" markdown>

## Environments

| Environment | What the agent does | Sees | Needs |
|---|---|---|---|
| [Sokoban](environments/sokoban.md) | Pushes boxes onto targets | Images or text | Nothing extra |
| [FrozenLake](environments/frozenlake.md) | Reaches the gift and avoids the holes | Images or text | Nothing extra |
| [Navigation](environments/navigation.md) | Finds an object in a home | First-person images | AI2-THOR server |
| [PrimitiveSkill](environments/primitive-skill.md) | Moves objects with a robot arm | Images or text | ManiSkill server |
| [SpatialGym](environments/spatial-gym.md) | Explores rooms, then answers spatial questions | Images | Dataset download |

[All environments](environments/index.md) compares them and lists their settings.

</div>

<div class="vg-section" markdown>

## How it works

<p class="vg-sub">The harness plays each episode and decides what the model sees. The estimator turns rewards into credit for each token. You can replace either one with one setting.</p>

<div class="vg-diagram" tabindex="0" role="group" aria-label="Diagram of the VAGEN training loop">
--8<-- "loop.svg"
</div>

[The training loop](concepts/overview.md) follows the data step by step.

</div>

<div class="vg-section" markdown>

## Run your first training

<div class="vg-try" markdown>
<div markdown>

**1. Install**

```bash
conda create -n vagen python=3.12 -y && conda activate vagen
git clone https://github.com/mll-lab-nu/VAGEN.git && cd VAGEN
bash scripts/install.sh
```

**2. Train**

```bash
wandb login
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
```

[Installation](get-started/installation.md) has the requirements. The
[quickstart](get-started/quickstart.md) explains each step.

</div>
<figure class="vg-run">
<ol>
<li><img src="assets/images/episode-0.webp" width="448" height="448" alt="Sokoban frame at the start of the episode">Start</li>
<li><img src="assets/images/episode-1.webp" width="448" height="448" alt="Sokoban frame after turn 1">Turn 1</li>
<li><img src="assets/images/episode-2.webp" width="448" height="448" alt="Sokoban frame after turn 2">Turn 2</li>
<li class="best"><img src="assets/images/episode-3.webp" width="448" height="448" alt="Sokoban frame after turn 3, with the box on the target">Turn 3, solved</li>
</ol>
<figcaption>What the agent learns to do: a Sokoban episode in three turns.</figcaption>
</figure>
</div>

</div>

<div class="vg-section" markdown>

## Why VAGEN

| Strength | What it gives you |
|---|---|
| **Credit across turns** | Estimators join an episode's rows first, so a reward reaches the turn that earned it, with [any context policy](concepts/advantage-estimators.md). |
| **Rewards for reasoning** | The agent's description of the world is [checked against the true state](guides/state-reward.md), by an exact parser or an LLM judge. |
| **Same loop for evaluation** | Training and [evaluation](guides/evaluation.md) play episodes with the same code, so the scores compare. |
| **Many models** | [Qwen2.5-VL, Qwen3-VL, Qwen3.5, InternVL3.5 and GLM-4.6V](guides/models.md), on SGLang or vLLM. |

</div>

<div class="vg-section" markdown>

## Built on, and how to cite

<p class="vg-sub">VAGEN runs on verl's agent loop. The paper appeared at NeurIPS 2025.</p>

| Area | Works |
|---|---|
| **Training** | [verl](https://github.com/volcengine/verl) · [SGLang](https://github.com/sgl-project/sglang) · [vLLM](https://github.com/vllm-project/vllm) |
| **Environments** | [AI2-THOR](https://ai2thor.allenai.org/) · [ManiSkill](https://github.com/haosulab/ManiSkill) · [Theory of Space](https://github.com/mll-lab-nu/Theory-of-Space) |
| **VAGEN** | [Paper](https://arxiv.org/abs/2510.16907) · [Project website](https://vagen-ai.github.io/) · [VAGEN-Legacy docs](https://vagen.readthedocs.io/en/vagen-legacy/) |

```bibtex
@inproceedings{wang2025vagen,
  title={VAGEN: Reinforcing World Model Reasoning for Multi-Turn VLM Agents},
  author={Kangrui Wang and Pingyue Zhang and Zihan Wang and Yaning Gao and Linjie Li and Qineng Wang and Hanyang Chen and Chi Wan and Yiping Lu and Zhengyuan Yang and Lijuan Wang and Ranjay Krishna and Jiajun Wu and Li Fei-Fei and Yejin Choi and Manling Li},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://arxiv.org/abs/2510.16907}
}
```

</div>
