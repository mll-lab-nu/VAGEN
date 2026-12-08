# Overview

VAGEN turns verl's single-turn PPO pipeline into a multi-turn agent trainer. verl owns the
distributed actor, critic, and rollout engine; VAGEN supplies the environments, the agent
loop that talks to them, the mapping from episodes to training rows, and estimators that
assign credit across turns.

## Dataflow

```mermaid
flowchart TD
    Y["Dataset YAML<br/>envs[]: name, seed, max_turns, config"] --> DS["AgenticDataset<br/>one row per seeded env instance"]
    DS --> ENV
    subgraph ENV["Environment (build_env)"]
        direction LR
        E[GymImageEnv] --> SR["StateRewardWrapper<br/>(if state_reward enabled)"] --> TL["TurnLimit(max_turns)"]
    end
    ENV <--> H["Harness.run_episode<br/>concat / no_concat / compact"]
    H <--> C["Client + model adapter"]
    C <--> RE["verl agent loop<br/>SGLang / vLLM server"]
    C --> ROWS["Rows: tokens, response mask,<br/>per-token rewards"]
    ROWS --> ADV["Advantage estimator<br/>algorithm.adv_estimator"]
    ADV --> PPO["PPO update<br/>actor (+ critic)"]
    PPO -. weight sync .-> RE
```

1. **Dataset.** `AgenticDataset` expands each `envs[]` entry of `data.train_files` /
   `data.val_files` into seeded rows. See [Dataset YAML](../reference/dataset.md).
2. **Environment.** `build_env` looks the environment up in
   `vagen/configs/env_registry.yaml` and wraps it for state reward and the turn limit.
3. **Harness.** The harness selected by `trainer.harness` owns the episode loop: it builds
   prompts, calls the model, and steps the environment. See
   [Context policies](context-policies.md).
4. **Client.** In training, the client sends requests through verl's agent loop to the
   colocated SGLang or vLLM server, rendered by the model adapter
   (`trainer.model_adapter`, see [Models](../guides/models.md)), and records token ids
   and logprobs.
5. **Rows and rewards.** Each conversation becomes one verl row. The response mask covers
   model tokens only; each environment reward sits on the last token of the turn that
   earned it ([state rewards](../guides/state-reward.md) sit on the section they score).
6. **Advantage estimator.** `algorithm.adv_estimator` regroups rows by episode so credit
   flows across turns. See [Advantage estimators](advantage-estimators.md).
7. **PPO update.** verl updates the actor (and critic) and syncs weights to the rollout
   engine. The synchronous trainer is the default; see
   [Async training](../guides/async-training.md) for verl's V1 trainer.

## Training and evaluation share the harness

Evaluation (`python -m vagen.evaluation`) uses the same `build_env` and `run_episode`; only
the client differs, calling any OpenAI-compatible endpoint instead of verl's engine. An
evaluation number is therefore comparable with a validation number when the environment
configs agree, and any [custom environment](../customize/environment.md) or
[harness](../customize/harness.md) works in both without changes.

## Glossary

Episode
:   One environment instance played from `reset` to termination or truncation.

Turn
:   One model response followed by one `env.step`. `max_turns` caps turns per episode.

Row
:   One training sample in verl's batch: one conversation. `concat` puts an episode in one
    row; `no_concat` and `compact` spread it over several.

Group / `uid`
:   The `actor_rollout_ref.rollout.n` episodes rolled out from the same dataset row.
    `trajectory_grpo` compares episodes within a group.

Data source
:   The `data_source` label on a dataset entry. Metrics are grouped by it; a `_test` or
    `_dev` suffix logs validation under `test/<name>/...` or `dev/<name>/...`.

## Where the code lives

| Package | Contents |
|---|---|
| `vagen/configs/` | `vagen_multiturn.yaml` (training defaults), `env_registry.yaml` |
| `vagen/envs/` | `GymImageEnv`, `TurnLimit`, `StateRewardWrapper`, and built-in environments |
| `vagen/harness/` | `BaseHarness` and the `concat`, `no_concat`, `compact` harnesses |
| `vagen/models/` | Model adapters |
| `vagen/rollout/` | `run_episode` and the client contract, shared by training and evaluation |
| `vagen/algorithms/` | Advantage estimators and their registry |
| `vagen/training/` | Entry point `vagen.training.main`, dataset, agent loop, trainer hooks, filters, metrics |
| `vagen/evaluation/` | Standalone evaluation runner and backends |
