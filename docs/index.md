# VAGEN

**VAGEN** trains vision-language model (VLM) agents with multi-turn reinforcement learning.
Beyond task success, it can reward the agent's **world-model reasoning**: state estimation
("what is the current state?") and transition modeling ("what comes next?"), scored by an
LLM judge or an exact parser. Training and evaluation run the same episode loop. VAGEN is
built on the [verl](https://github.com/volcengine/verl) 0.9 agent loop; the
[Overview](concepts/overview.md) explains the architecture.

```mermaid
flowchart LR
    D[Dataset YAML] --> E[Environment]
    E <--> H[Harness<br/>concat / no_concat / compact]
    H <--> R[Rollout engine<br/>SGLang / vLLM]
    H --> T[Token rewards]
    T --> A[Advantage estimator]
    A --> P[PPO update]
    P -. weight sync .-> R
```

<div class="grid cards" markdown>

-   **[Quickstart](get-started/quickstart.md)**: install VAGEN, train Qwen2.5-VL-3B on Sokoban, and evaluate the checkpoint.
-   **[State reward](guides/state-reward.md)**: score `<perception>` and `<prediction>` with an LLM judge or exact scorer.
-   **[Evaluation](guides/evaluation.md)**: benchmark a trained checkpoint, an open-weight model, or a hosted API.
-   **[Custom environment](customize/environment.md)**: subclass `GymImageEnv`, register it, and train on it.

</div>

## What is supported

| Component | Supported |
|---|---|
| **[Environments](reference/environments.md)** | Sokoban, FrozenLake, Navigation (AI2-THOR), PrimitiveSkill (ManiSkill), SpatialGym |
| **[Model families](guides/models.md)** | Qwen2.5-VL, Qwen3-VL, Qwen3.5 (including native thinking), InternVL3.5, GLM-4.6V-Flash |
| **Rollout engines** | SGLang (default), vLLM |
| **[Context policies](concepts/context-policies.md)** | `concat`, `no_concat`, `compact`, or your own harness |
| **[Advantage estimators](concepts/advantage-estimators.md)** | `default_gae`, `turn_level_gae`, `token_level_gae`, `bi_level_gae`, `trajectory_grpo`, and verl's per-row estimators |

## Links

- [Paper (arXiv:2510.16907)](https://arxiv.org/abs/2510.16907), NeurIPS 2025
- [Project website](https://vagen-ai.github.io/)
- [GitHub repository](https://github.com/mll-lab-nu/VAGEN)
- [VAGEN-Legacy documentation](https://vagen.readthedocs.io/en/vagen-legacy/) for the previous full-featured release
