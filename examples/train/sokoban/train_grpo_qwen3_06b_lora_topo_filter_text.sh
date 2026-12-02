#!/usr/bin/env bash
# sokoban (text) | grpo + LoRA + top-p filter | concat | Qwen3-0.6B
#
# No KL term: under LoRA the reference is the actor with the adapter off, and this
# trainer path registers no RefPolicy worker for it (KeyError before step 0).
#
#   bash examples/train/sokoban/train_grpo_qwen3_06b_lora_topo_filter_text.sh [hydra overrides...]
#
# Every value below is passed explicitly; appended overrides win. Shared defaults that
# are not listed here live in vagen/configs/vagen_multiturn.yaml.

set -xeuo pipefail
# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}

# ---- user-adjustable ----
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
PROJECT_NAME=${PROJECT_NAME:-vagen_experiments}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_grpo_qwen3_06b_topp_filter_lora_text}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-1}
SEED=${SEED:-1}
# ---- end user-adjustable ----

python3 -m vagen.training.main \
    actor_rollout_ref.rollout.full_determinism=True \
    actor_rollout_ref.actor.fsdp_config.full_determinism=True \
    actor_rollout_ref.ref.fsdp_config.full_determinism=True \
    critic.fsdp.full_determinism=True \
    data.train_files=examples/train/sokoban/train_sokoban_wm_think_text.yaml \
    data.val_files="[examples/train/sokoban/test_sokoban_wm_think_text.yaml,examples/train/sokoban/dev_sokoban_wm_think_text.yaml]" \
    ++trainer.best_actor_data_source=sokoban_dev \
    actor_rollout_ref.model.path="${MODEL}" \
    critic.model.path="${MODEL}" \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.optim.lr=3e-5 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.max_model_len=5000 \
    trainer.log_val_generations=16 \
    trainer.harness=concat \
    data.train_batch_size=16 \
    data.max_response_length=4000 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.max_num_batched_tokens=5000 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.rollout.load_format=safetensors \
    filter.enable=True \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.save_freq=40 \
    trainer.test_freq=20 \
    trainer.total_training_steps=401 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    seed="${SEED}" \
    "$@"
