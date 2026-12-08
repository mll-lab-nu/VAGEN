# Training

This guide covers running and resuming a training job, checkpoints, the best actor,
validation logs, and batch filters. It assumes you have finished the
[Quickstart](../get-started/quickstart.md).

## How a training script works

Each script under `examples/train/<env>/` sets a few variables, then makes one
`python3 -m vagen.training.main` call.

- **Variables** (`MODEL`, `PROJECT_NAME`, `EXPERIMENT_NAME`, `NGPUS_PER_NODE`, `SEED`) are read from the
  environment, so `MODEL=... bash script.sh` changes them.
- **Hydra overrides** you append come last and win over the script's own. For `+`/`++`, see
  [Configuration](../reference/configuration.md#how-a-run-is-configured).
- **Defaults** come from `vagen/configs/vagen_multiturn.yaml`, layered on verl's
  `ppo_trainer` config.
- **Paths:** a relative data YAML is taken from your current directory if it exists there,
  otherwise from the VAGEN checkout. A relative `trainer.experiment_dir` always resolves
  against the checkout, so you can launch from any directory.

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    trainer.total_training_steps=201 trainer.experiment_name=my_run
```

Each run writes to `trainer.experiment_dir`, `exps/<project_name>/<experiment_name>` by default:

```text
exps/<project_name>/<experiment_name>/
├── verl_checkpoints/        # trainer.default_local_dir (global_step_<N>/, best_actor/)
├── rollout_data/            # trainer.rollout_data_dir
└── validation/              # trainer.validation_data_dir
```

## Scaling GPUs

Set `NGPUS_PER_NODE` (or `trainer.n_gpus_per_node`). For more than one node, also set
`trainer.nnodes` and start a Ray cluster across the nodes first. verl requires
`data.train_batch_size × actor_rollout_ref.rollout.n` to be divisible by the total GPU
count and fails at startup otherwise.

```bash
NGPUS_PER_NODE=8 bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
```

## Checkpoints and resuming

VAGEN saves every `trainer.save_freq` steps (`100`; verl's own default `-1` never saves) and
at the last step. To resume, rerun the same command (same `project_name` and
`experiment_name`): `trainer.resume_mode: auto` loads the step in
`latest_checkpointed_iteration.txt`. Set `resume_mode=disable` to start fresh, or
`resume_path` to load a specific step:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh trainer.resume_mode=resume_path \
    trainer.resume_from_path=/abs/path/to/verl_checkpoints/global_step_200
```

- **Retention.** `trainer.max_actor_ckpt_to_keep` and `trainer.max_critic_ckpt_to_keep`
  default to `1` and count every `global_step_*` on disk, including those from before a
  resume. Set `null` to keep everything.
- **Contents.** `actor_rollout_ref.actor.checkpoint.save_contents` defaults to
  `['model', 'hf_model', 'optimizer', 'extra']`. `hf_model` writes a plain Hugging Face model
  to `global_step_<N>/actor/huggingface`, which you can [evaluate](evaluation.md) directly.

## Best actor

With `trainer.save_best_actor: true` (the default), every validation that beats the best
score so far saves the actor shards, a `huggingface/` model, and `best.json` to
`verl_checkpoints/best_actor/`. It never changes `latest_checkpointed_iteration.txt` and is
never pruned; on resume, the score to beat is read back from `best.json`.

Selection is the mean of `<metric>/mean@1` over the selected validation sources, never a
`*_test` source. These keys are not declared in the base config and shipped scripts may set
them, so use `++`:

| Key | Default | Description |
|---|---|---|
| `++trainer.best_actor_metric` | `reward` | Validation variable, e.g. `traj_success`. `reward` includes the format bonus. |
| `++trainer.best_actor_data_source` | unset | One source (e.g. `sokoban_dev`), or `dev` for every `*_dev` source. Unset: every non-test source. |
| `++trainer.best_actor_mode` | `max` | `max` or `min`; a tie never counts as better. |

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh ++trainer.best_actor_metric=traj_success
```

## Validation logging

Validation runs every `trainer.test_freq` steps (`20`) and before training
(`trainer.val_before_train: true`).

With `trainer.split_metric_names: true` (the default), sources ending in `_test` or `_dev`
are renamed by split; other sources keep verl's names:

```text
val-core/sokoban_test/reward/mean@1      ->  test/sokoban/reward/mean@1
val-aux/sokoban_dev/traj_success/mean@1  ->  dev/sokoban/traj_success/mean@1
```

With the `wandb` logger, `trainer.log_val_generations` (`32`, `0` turns it off) episodes per
validation go to the `val/episodes` table with transcripts and frames.
`trainer.val_log_select` picks which: `balanced` (default; mixed at
`trainer.val_log_success_ratio`, `0.5`), `first`, `failures`, `successes`, `worst`, or `best`.

!!! note "Training reward under `no_concat` and `compact`"
    These policies split an episode into several rows, so verl's per-row means understate
    the episode reward. VAGEN replaces `critic/score/mean` with the per-episode
    `custom_metrics/train/episode_score/mean` (row values move to `critic/score/by_row/*`);
    `critic/rewards/*` stays per row, so compare policies on `critic/score/mean`.

## Rollout dumps

verl writes every training step's rollouts to `trainer.rollout_data_dir/<step>.jsonl` and
every validation to `trainer.validation_data_dir`; set either to `null` to turn it off.
Append `trainer.log_image.enable=true` to also save environment frames as PNGs under
`rollout_data_dir/image_<step>/`.

## Filtering training batches

A filter drops prompt groups after advantage computation and before the actor and critic
updates. The built-in filters rank groups (episodes sharing a prompt) by reward variance, so
they need `actor_rollout_ref.rollout.n > 1`. Filtering is off by default
(`filter.enable: false`).

| `filter.name` | `filter_kwargs` | Keeps |
|---|---|---|
| `reward_variance_top_p` (default) | `top_p` (`0.9`), `ddof` (`0`) | Groups, highest variance first, until they hold `top_p` of the total variance. Scales kept advantages by `sqrt(selected / total)` (`filter/train/top_p/loss_scale`), which changes the effective learning rate. |
| `reward_variance` | `topk` (`0.2`), `ddof` (`0`) | The `ceil(topk × groups)` highest-variance groups. |

```bash
bash examples/train/sokoban/train_grpo_qwen25vl3b.sh filter.enable=true filter.filter_kwargs.top_p=0.8
bash examples/train/sokoban/train_grpo_qwen25vl3b.sh \
    filter.enable=true filter.name=reward_variance +filter.filter_kwargs.topk=0.2
```

A `filter_kwargs` key the filter does not read is ignored. `train_grpo_qwen25vl3b_filter.sh`
ships with filtering on. Statistics are logged under `filter/train/`. To write your own, see
[Custom filter](../customize/filter.md).
