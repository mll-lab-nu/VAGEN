# Quickstart

Train Qwen2.5-VL-3B on Sokoban with PPO and GAE, watch it learn in W&B, and evaluate the
best checkpoint. This is the recommended first run: the `concat` context policy (one row
per episode) with the `default_gae` estimator and a critic.

**Prerequisites**

- VAGEN installed with SGLang or vLLM ([Installation](installation.md)).
- 4 GPUs (see [Use fewer or more GPUs](#use-fewer-or-more-gpus) to change this).
- A [W&B](https://wandb.ai/) account.

Run every command from the root of your VAGEN checkout.

## 1. Log in to W&B

```bash
wandb login
```

## 2. Train

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
```

The run trains for 401 steps of 128 episodes (up to 5 turns each). It validates on the
test and dev splits before training and every 20 steps, saves a checkpoint every 100 steps
and at the last step, and keeps the actor with the best dev reward as `best_actor`. It logs
to W&B project `vagen_experiments`, run `sokoban_default_gae_qwen25vl3b`.

Any argument you append is a Hydra override and wins over the script, for example
`seed=2` or `trainer.total_training_steps=200`. In a vLLM environment, append
`actor_rollout_ref.rollout.name=vllm`. The script also reads `MODEL`, `PROJECT_NAME`,
`EXPERIMENT_NAME`, `NGPUS_PER_NODE`, and `SEED` from the environment. See
[Training](../guides/training.md) for the full set of trainer options.

### Use fewer or more GPUs

Set `NGPUS_PER_NODE`, and lower `data.train_batch_size` with fewer GPUs:

```bash
NGPUS_PER_NODE=2 bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
  data.train_batch_size=64
```

Keep `data.train_batch_size` a multiple of `actor_rollout_ref.actor.ppo_mini_batch_size`
(32 in this script). On 8 GPUs, `NGPUS_PER_NODE=8` with the default batch size of 128 works.

## 3. Watch the run

Validation metrics are grouped by split: data source `sokoban_dev` logs under
`dev/sokoban/...` and `sokoban_test` under `test/sokoban/...`.

| W&B key | Meaning |
|---|---|
| `dev/sokoban/traj_success/mean@1` | Fraction of dev episodes solved; the main signal |
| `dev/sokoban/reward/mean@1` | Mean dev episode reward; `best_actor` is selected on this |
| `custom_metrics/train/episode_score/mean` | Mean training episode reward |
| `custom_metrics/train/episode_turns/mean` | Turns per training episode (verl's `num_turns/*` counts 1 per row) |

## 4. Find the checkpoints

Outputs go under `exps/<project_name>/<experiment_name>/` in your VAGEN checkout:

```text
exps/vagen_experiments/sokoban_default_gae_qwen25vl3b/verl_checkpoints/
├── global_step_401/actor/huggingface/   # newest periodic checkpoint
├── best_actor/huggingface/              # actor from the best dev validation
└── latest_checkpointed_iteration.txt
```

Evaluate `best_actor/huggingface`. Rerunning the same training command resumes from the latest
periodic checkpoint. Retention, resumption, and best-actor selection are covered in
[Training](../guides/training.md).

## 5. Evaluate the checkpoint

When training has finished and the GPUs are free, serve the best actor and run 128 Sokoban
episodes on seeds disjoint from training:

```bash
MODEL_PATH=$PWD/exps/vagen_experiments/sokoban_default_gae_qwen25vl3b/verl_checkpoints/best_actor/huggingface \
  bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh
```

In a vLLM environment, use `examples/evaluate/sokoban/vllm/eval_qwen25_vl_3b.sh`. The
script starts a local model server on one GPU, runs the episodes through the same harness
that training uses, and stops the server. Results land in
`examples/evaluate/sokoban/eval_runs/rollouts/eval_sokoban/sokoban_default_gae_qwen25vl3b-best_actor/`;
each tag directory's `summary.json` holds `success_rate`, `avg_cumulative_reward`, and
`avg_turns`.

Run the same command with `MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct` for the base-model
baseline. See [Evaluation](../guides/evaluation.md) for other models and settings.
