#!/usr/bin/env bash
# sokoban | default_gae | concat | Qwen2.5-VL-3B + state reward (LLM judge)
#
# Scores <perception>/<prediction> with an LLM judge, which this script starts and stops
# (scripts/start_judge.sh). To use a judge you already run, on any host:
#   START_JUDGE=0 JUDGE_URL=http://host:port bash examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh
#
#   bash examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh [hydra overrides...]
#
# Every value below is passed explicitly; appended overrides win. Shared defaults that
# are not listed here live in vagen/configs/vagen_multiturn.yaml.

set -xeuo pipefail
# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}

# ---- user-adjustable ----
MODEL=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
PROJECT_NAME=${PROJECT_NAME:-vagen_experiments}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_default_gae_sr_qwen25vl3b}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
SEED=${SEED:-1}
# ---- end user-adjustable ----

source "$(dirname "$0")/../../../scripts/start_judge.sh"

python3 -m vagen.training.main \
    actor_rollout_ref.rollout.full_determinism=True \
    actor_rollout_ref.actor.fsdp_config.full_determinism=True \
    actor_rollout_ref.ref.fsdp_config.full_determinism=True \
    critic.fsdp.full_determinism=True \
    data.train_files=examples/train/sokoban/train_sokoban_vision_sr.yaml \
    data.val_files="[examples/train/sokoban/test_sokoban_vision_sr.yaml,examples/train/sokoban/dev_sokoban_vision_sr.yaml]" \
    ++trainer.best_actor_data_source=sokoban_dev \
    ++data.env_overrides.state_reward.judge_base_url="${JUDGE_URL}/v1" \
    actor_rollout_ref.model.path="${MODEL}" \
    critic.model.path="${MODEL}" \
    critic.enable=True \
    algorithm.adv_estimator=default_gae \
    trainer.harness=concat \
    data.train_batch_size=128 \
    data.max_response_length=4000 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_batched_tokens=10000 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.save_freq=100 \
    trainer.test_freq=20 \
    trainer.total_training_steps=401 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    seed="${SEED}" \
    "$@"
