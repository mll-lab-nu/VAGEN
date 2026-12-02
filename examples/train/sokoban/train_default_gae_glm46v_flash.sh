#!/usr/bin/env bash
# sokoban | default_gae | GLM-4.6V-Flash
#
# GLM-4.6V is prompted for canonical free-think; native boxed actions still execute but
# are marked malformed and get no format reward. compact_budget 1400: a five-turn episode
# is ~1138 tokens, so this fits two turns and still compacts long episodes.
#
#   bash examples/train/sokoban/train_default_gae_glm46v_flash.sh [hydra overrides...]
#
# Every value below is passed explicitly; appended overrides win. Shared defaults that
# are not listed here live in vagen/configs/vagen_multiturn.yaml.

set -xeuo pipefail
# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}

# ---- user-adjustable ----
MODEL=${MODEL:-zai-org/GLM-4.6V-Flash}
HARNESS=${HARNESS:-concat}   # concat | no_concat | compact
PROJECT_NAME=${PROJECT_NAME:-vagen_experiments}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_default_gae_glm46v_flash_${HARNESS}}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
SEED=${SEED:-1}
# ---- end user-adjustable ----

# vLLM <=0.22 applies NeoX-style multimodal RoPE to GLM's GPT-J layout (vLLM PR #42765);
# this opt-in patch (verl/sitecustomize.py) fixes it and leaves other models alone.
export VERL_ENABLE_VLLM_GPTJ_MROPE_PATCH=1

python3 -m vagen.training.main \
    actor_rollout_ref.rollout.full_determinism=True \
    actor_rollout_ref.actor.fsdp_config.full_determinism=True \
    actor_rollout_ref.ref.fsdp_config.full_determinism=True \
    critic.fsdp.full_determinism=True \
    data.train_files=examples/train/sokoban/train_sokoban_vision_glm.yaml \
    data.val_files="[examples/train/sokoban/test_sokoban_vision_glm.yaml,examples/train/sokoban/dev_sokoban_vision_glm.yaml]" \
    ++trainer.best_actor_data_source=sokoban_dev \
    data.apply_chat_template_kwargs.enable_thinking=True \
    actor_rollout_ref.model.path="${MODEL}" \
    critic.model.path="${MODEL}" \
    critic.enable=True \
    algorithm.adv_estimator=default_gae \
    trainer.harness="${HARNESS}" \
    trainer.compact_budget=1400 \
    trainer.compact_summary_budget=128 \
    data.train_batch_size=128 \
    data.max_prompt_length=1400 \
    data.max_response_length=4000 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=0.8 \
    actor_rollout_ref.rollout.top_k=2 \
    actor_rollout_ref.rollout.top_p=0.6 \
    actor_rollout_ref.rollout.repetition_penalty=1.1 \
    actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.8 \
    actor_rollout_ref.rollout.val_kwargs.top_k=2 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.max_model_len=6000 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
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
