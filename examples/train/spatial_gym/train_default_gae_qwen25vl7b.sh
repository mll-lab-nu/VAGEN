#!/usr/bin/env bash
# spatial_gym | default_gae | concat | Qwen2.5-VL-7B
#
# Needs the room dataset (not in git):
#   hf download yw12356/spatial_gym_dataset --repo-type dataset --local-dir vagen/envs/spatial_gym/room_data
# Validates on test only: training uses every room, so there is no disjoint dev -- and no
# best actor is kept (save_best_actor=False), since selecting on test is refused.
# max_response_length holds the WHOLE episode, because the reward is paid only on the final
# cogmap turn after 10 exploration turns: 11 x 1024 + 10 x 700 (observations) = 18264.
#
#   bash examples/train/spatial_gym/train_default_gae_qwen25vl7b.sh [hydra overrides...]
#
# Every value below is passed explicitly; appended overrides win. Shared defaults that
# are not listed here live in vagen/configs/vagen_multiturn.yaml.

set -xeuo pipefail
# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}

# ---- user-adjustable ----
MODEL=${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
PROJECT_NAME=${PROJECT_NAME:-vagen_spatial_gym}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-spatial_gym_default_gae_qwen25vl7b}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
SEED=${SEED:-1}
# ---- end user-adjustable ----

python3 -m vagen.training.main \
    actor_rollout_ref.rollout.full_determinism=True \
    actor_rollout_ref.actor.fsdp_config.full_determinism=True \
    actor_rollout_ref.ref.fsdp_config.full_determinism=True \
    critic.fsdp.full_determinism=True \
    data.train_files=examples/train/spatial_gym/train_spatial_gym_vision.yaml \
    data.val_files=examples/train/spatial_gym/test_spatial_gym_vision.yaml \
    trainer.save_best_actor=False \
    actor_rollout_ref.model.path="${MODEL}" \
    critic.model.path="${MODEL}" \
    critic.enable=True \
    algorithm.adv_estimator=default_gae \
    trainer.harness=concat \
    data.train_batch_size=32 \
    data.max_prompt_length=4000 \
    data.max_response_length=18432 \
    actor_rollout_ref.rollout.max_model_len=22528 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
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
