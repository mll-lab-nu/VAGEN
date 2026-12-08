# Training configuration

This page lists the training keys VAGEN adds, reads, or sets differently from verl. For
`envs[]`, seeds and per-turn budgets see [Dataset YAML](dataset.md).

## How a run is configured

Precedence, lowest to highest: verl's `ppo_trainer`, `vagen/configs/vagen_multiturn.yaml`,
the training script's overrides, then arguments you append. Every shipped script ends with
`"$@"`, so appended overrides win:

```bash
NGPUS_PER_NODE=2 bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    data.train_batch_size=64 trainer.save_freq=25
```

`key=value` overrides an existing key, `+key=value` adds a new one, and `++key=value` adds
or overrides. The Key column below shows the prefix each key needs on the command line.
Quote list values: `data.val_files="[a.yaml,b.yaml]"`. A relative `trainer.experiment_dir`
resolves against the VAGEN checkout; a relative data YAML is taken from the working
directory if it exists there, else from the checkout.

## Core

| Key | Default | Description |
|---|---|---|
| `seed` | `1` | One seed for data order, rollout sampling and model initialisation. |
| `full_determinism` | `true` | Bit-reproducible rollouts and training (V0 trainer only). |
| `++data.base_seed` | `0` | Global offset for environment seeds; see [Seeds](dataset.md#seeds). |
| `++data.env_overrides.<key>` | unset | Deep-merged into every env entry's `config`, train and validation, e.g. `++data.env_overrides.state_reward.scorer=exact` (`++` also overrides a key the script already sets). |
| `++data.train_env_overrides.<key>` | unset | As above, training data only. |
| `data.train_max_samples`, `data.val_max_samples` | `-1` | Use only the first N dataset rows, e.g. for a smoke test; `-1` uses all. |
| `trainer.experiment_name` | required | Every script sets it. |
| `trainer.experiment_dir` | `exps/${trainer.project_name}/${trainer.experiment_name}` | Root for checkpoints, rollout and validation dumps. |

## Context policy and model

| Key | Default | Description |
|---|---|---|
| `trainer.harness` | `concat` | `concat`, `no_concat`, `compact`, a registered name, or an import path `pkg.mod:Class`. See [Context policies](../concepts/context-policies.md). |
| `trainer.compact_budget` | `4000` | `compact` only: conversation size that triggers a summary; `null` disables this trigger. See [Sizing the compaction budgets](../concepts/context-policies.md#sizing-the-compaction-budgets). |
| `trainer.compact_summary_budget` | `null` | `compact` only: largest summary; `null` derives `max(1, min(response_length_per_turn, compact_budget // 4))`. |
| `trainer.model_adapter` | `auto` | Chat-template and multimodal rendering: `auto`, `qwen`, `internvl` or `glm`. See [Models](../guides/models.md). |
| `actor_rollout_ref.model.external_lib` | `null` | Module(s) imported in every verl worker, to register a custom harness or loss. See [Custom harness](../customize/harness.md). |

## Advantage estimator

| Key | Default | Description |
|---|---|---|
| `algorithm.adv_estimator` | `default_gae` | See [Advantage estimators](../concepts/advantage-estimators.md). verl's per-row estimators are `concat`-only. |
| `critic.enable` | unset | Set `True` with every VAGEN GAE estimator, including the default `default_gae`; VAGEN refuses to start without a critic. Every shipped GAE script sets it. |
| `algorithm.gamma` | `1.0` | Discount. Must be `1.0` for `bi_level_gae`. |
| `algorithm.lam` | `1.0` | GAE lambda. |
| `++algorithm.gamma_turn`, `++algorithm.lambda_turn`, `++algorithm.lambda_token`, `++algorithm.bi_level_mix` | `0.95`, `0.95`, `1.0`, `0.75` | `bi_level_gae` only. |

## Run length and checkpoints

| Key | Default | Description |
|---|---|---|
| `trainer.total_training_steps` | `401` | Run length and LR-schedule horizon. `trainer.total_epochs` is `100000` so this is the binding limit. |
| `trainer.save_freq` | `100` | Steps between checkpoints (verl's default `-1` never saves). |
| `trainer.test_freq` | `20` | Steps between validations. |
| `trainer.val_before_train` | `true` | Validate at step 0. |
| `trainer.default_local_dir` | `${trainer.experiment_dir}/verl_checkpoints` | Checkpoint root. |
| `trainer.max_actor_ckpt_to_keep`, `trainer.max_critic_ckpt_to_keep` | `1` | `global_step_*` checkpoints kept, counting those written before a resume. |
| `actor_rollout_ref.actor.checkpoint.save_contents` | `['model', 'hf_model', 'optimizer', 'extra']` | `hf_model` writes a Hugging Face copy you can evaluate directly. |
| `trainer.save_best_actor` | `true` | Keep the best-validating actor in `best_actor/` under `trainer.default_local_dir`. |
| `++trainer.best_actor_metric` | `reward` | `<var>` in the validation key `<var>/mean@1`, e.g. `traj_success`. |
| `++trainer.best_actor_data_source` | unset | One data source, or `dev` for every `*_dev` source. Unset selects on every source except test splits. |
| `++trainer.best_actor_mode` | `max` | `max` or `min`. |

See [Training](../guides/training.md) for resumption, retention and best-actor selection.

## Logging

| Key | Default | Description |
|---|---|---|
| `trainer.split_metric_names` | `true` | Log `val-*/<env>_test/...` as `test/<env>/...` and `val-*/<env>_dev/...` as `dev/<env>/...`. |
| `trainer.log_val_generations` | `32` | Validation episodes logged to W&B each round. |
| `trainer.val_log_select` | `balanced` | `balanced`, `first`, `failures`, `successes`, `worst` or `best`. |
| `trainer.val_log_success_ratio` | `0.5` | Share of successes under `balanced`. |
| `trainer.rollout_data_dir` | `${trainer.experiment_dir}/rollout_data` | Per-step training rollout dumps (JSONL). |
| `trainer.validation_data_dir` | `${trainer.experiment_dir}/validation` | Validation dumps (JSONL). |
| `trainer.log_image.enable` | `false` | Also write environment frames beside the rollout dumps. |

## Filters

| Key | Default | Description |
|---|---|---|
| `filter.enable` | `false` | Filter rollout groups before the update. |
| `filter.name` | `reward_variance_top_p` | A registered filter. See [Custom filter](../customize/filter.md). |
| `filter.filter_kwargs` | `{top_p: 0.9}` | Keyword arguments for the filter; unknown keys are ignored. Add other keys with `+filter.filter_kwargs.<key>=<value>`. |

## Async trainer (verl V1)

| Key | Default | Description |
|---|---|---|
| `trainer.use_v1` | `false` | `true` selects verl V1 `colocate_async`; also pass `full_determinism=False`. VAGEN derives `transfer_queue.enable` and the agent-loop manager from it. See [Async training](../guides/async-training.md). |
| `trainer.v1.colocate_async.max_inflight_steps` | `2` | Most policy versions one training group may span; `0` disables the bound. |

## Hugging Face Hub upload

| Key | Default | Description |
|---|---|---|
| `huggingface_hub.hf_save_freq` | `null` | Steps between uploads; a multiple of `trainer.save_freq`. `null` disables upload. |
| `huggingface_hub.repo_id` | `vagen-training` | Target repository; prefixed with your username when it has no `/`. |
| `huggingface_hub.private` | `false` | Create the repository as private. |
| `huggingface_hub.upload_contents` | `['hf_model']` | Checkpoint contents to upload. |

## verl defaults that VAGEN changes

| Key | VAGEN default |
|---|---|
| `data.train_batch_size` | `128` (episodes per step) |
| `data.apply_chat_template_kwargs.enable_thinking` | `False`; see [Models](../guides/models.md) |
| `actor_rollout_ref.rollout.name` | `sglang` |
| `actor_rollout_ref.rollout.gpu_memory_utilization` | `0.6` |
| `actor_rollout_ref.actor.optim.lr` / `critic.optim.lr` | `1e-6` / `1e-5` |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | `32` |
| `actor_rollout_ref.actor.use_kl_loss`, `algorithm.kl_ctrl.kl_coef` | `False`, `0.0` |
| FSDP `param_offload`, `optimizer_offload` (actor, critic, reference) | `True` |
| `trainer.n_gpus_per_node` | `4`; shipped scripts set it from `NGPUS_PER_NODE` |

`data.max_prompt_length` (`1000`) and `data.max_response_length` (`4000`) are covered in
[Token budgets](dataset.md#token-budgets). The V0 trainer builds a reference policy only
with LoRA: `actor_rollout_ref.actor.use_kl_loss=True` or `algorithm.use_kl_in_reward=True` without LoRA fails
at startup.
