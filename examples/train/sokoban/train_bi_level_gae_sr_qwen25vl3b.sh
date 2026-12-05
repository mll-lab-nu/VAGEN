#!/usr/bin/env bash
# sokoban | bi_level_gae | concat | Qwen2.5-VL-3B + state reward
#
# Validates on test and dev; the best actor is selected on dev by traj_success.
# State reward is scored exactly against the true layout, so no judge is started.
#
# To score with an LLM judge instead (scripts/launch_judge.sh, Qwen3-4B on :8123):
#   1. add this line above the python call; it starts the judge, waits for it and
#      stops it on exit (START_JUDGE=0 JUDGE_URL=http://host:port to reuse one you run):
#        source "$(dirname "$0")/../../../scripts/start_judge.sh"
#   2. change +data.env_overrides.state_reward.scorer=exact to =judge
#      and add ++data.env_overrides.state_reward.judge_base_url="${JUDGE_URL}/v1"
#   3. lower rollout.gpu_memory_utilization=0.6 below to 0.5 so the judge (TP4, ~14 GB)
#      and the actor update fit on the same GPUs
#
#   bash examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh [hydra overrides...]
#
# Every value below is passed explicitly; appended overrides win. Shared defaults that
# are not listed here live in vagen/configs/vagen_multiturn.yaml.

set -xeuo pipefail
# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}

# ---- user-adjustable ----
MODEL=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
PROJECT_NAME=${PROJECT_NAME:-vagen-experiments}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_bi_level_gae_state_reward_qwen25vl3b}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
SEED=${SEED:-1}
# ---- end user-adjustable ----

python3 -m vagen.training.main \
    data.train_files=examples/train/sokoban/train_sokoban_vision_sr.yaml \
    data.val_files="[examples/train/sokoban/test_sokoban_vision_sr.yaml,examples/train/sokoban/dev_sokoban_vision_sr.yaml]" \
    actor_rollout_ref.model.path="${MODEL}" \
    critic.model.path="${MODEL}" \
    critic.enable=True \
    algorithm.adv_estimator=bi_level_gae \
    algorithm.gamma=1.0 \
    algorithm.lam=1.0 \
    +algorithm.gamma_turn=0.7 \
    +algorithm.lambda_turn=0.95 \
    +algorithm.lambda_token=1.0 \
    +algorithm.bi_level_mix=0.75 \
    trainer.harness=concat \
    seed="${SEED}" \
    data.train_batch_size=128 \
    data.max_response_length=4000 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.full_determinism=True \
    actor_rollout_ref.rollout.skip_tokenizer_init=False \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_batched_tokens=10000 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.actor.fsdp_config.full_determinism=True \
    actor_rollout_ref.ref.fsdp_config.full_determinism=True \
    critic.fsdp.full_determinism=True \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.save_freq=100 \
    trainer.test_freq=20 \
    trainer.total_training_steps=401 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    ++trainer.best_actor_data_source=sokoban_dev \
    +trainer.best_actor_metric=traj_success \
    +data.env_overrides.state_reward.scorer=exact \
    +data.env_overrides.state_reward.score_base=0.432 \
    +data.env_overrides.state_reward.aggregation=episode_mean \
    +data.train_env_overrides.state_reward.prediction_scoring=change \
    +data.env_overrides.state_reward.state_estimation.reward=0.10 \
    +data.env_overrides.state_reward.transition_prediction.reward=0.10 \
    +data.env_overrides.prompt_examples=balanced \
    "$@"
