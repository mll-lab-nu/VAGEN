#!/usr/bin/env bash
# sokoban | default_gae | concat | Qwen3.5-4B with native thinking ON
#
# Baseline: train_default_gae_qwen35_4b.sh (thinking off) reaches 0.97 success.
# Three settings must line up, and each fails silently on its own:
#   1. enable_thinking=True leaves <think> OPEN in the prompt so reasoning is generated
#      (False pre-closes an empty <think></think>).
#   2. prompt_format: free_think (in the yaml) asks for </think> then <answer>.
#   3. The engine reasoning settings enforce the yaml's thinking_token_budget. The nested
#      quotes around '<think>' are load-bearing: Hydra's lexer rejects a bare <think>.
# Budget: 5 x 2048 + 4 x 96 (observation) = 10624 <= max_response_length 11264.
#
#   bash examples/train/sokoban/train_default_gae_qwen35_4b_think.sh [hydra overrides...]
#
# Every value below is passed explicitly; appended overrides win. Shared defaults that
# are not listed here live in vagen/configs/vagen_multiturn.yaml.

set -xeuo pipefail
# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}

# ---- user-adjustable ----
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
PROJECT_NAME=${PROJECT_NAME:-vagen_experiments}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_default_gae_qwen35_4b_think}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
SEED=${SEED:-1}
# ---- end user-adjustable ----

python3 -m vagen.training.main \
    actor_rollout_ref.rollout.full_determinism=True \
    actor_rollout_ref.actor.fsdp_config.full_determinism=True \
    actor_rollout_ref.ref.fsdp_config.full_determinism=True \
    critic.fsdp.full_determinism=True \
    data.train_files=examples/train/sokoban/train_sokoban_vision_free_think.yaml \
    data.val_files="[examples/train/sokoban/test_sokoban_vision_free_think.yaml,examples/train/sokoban/dev_sokoban_vision_free_think.yaml]" \
    ++trainer.best_actor_data_source=sokoban_dev \
    data.apply_chat_template_kwargs.enable_thinking=True \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.reasoning_start_str="'<think>'" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.reasoning_end_str="'</think>'" \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.reasoning_parser=qwen3 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_strict_thinking=True \
    actor_rollout_ref.model.path="${MODEL}" \
    critic.model.path="${MODEL}" \
    critic.enable=True \
    algorithm.adv_estimator=default_gae \
    trainer.harness=concat \
    data.train_batch_size=128 \
    data.max_response_length=11264 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_batched_tokens=13312 \
    actor_rollout_ref.rollout.max_model_len=13312 \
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
