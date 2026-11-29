#!/bin/bash
# sokoban - grpo - concat - Qwen/Qwen3-0.6B
#
# No KL term, though this script used to ask for one. It needs a reference policy and
# this trainer path has none to give: under LoRA the reference is the actor with the
# adapter off, so main_ppo registers no RefPolicy worker while the separated trainer asks
# for one regardless -- KeyError before step 0. Without LoRA it registers ActorRolloutRef
# instead, which that trainer does not look for either.
#
# Per-experiment settings only. Everything that makes a VAGEN run work at all lives in
# vagen/configs/training_defaults.flags and is read below -- in particular the two flags that
# select VAGEN's agent loop. Without them verl runs its own, and the job comes up looking
# healthy while none of this repo's rollout code executes -- so the shared flags file is
# the single place those live, and this script holds only what makes it this experiment.
#
# Anything after "${BASE[@]}" overrides it, and anything on the command line overrides
# that, so a one-off sweep needs no edit here.
set -eo pipefail

V=$(cd "$(dirname "$0")/../../.." && pwd)
SCRIPTDIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_NAME=${PROJECT_NAME:-vagen_experiments}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sokoban_grpo_qwen3_06b_topp_filter_lora_text}
EXPERIMENT_DIR=${EXPERIMENT_DIR:-$V/exps/$PROJECT_NAME/$EXPERIMENT_NAME}
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
FULL_DETERMINISM=${FULL_DETERMINISM:-True}
# The best actor is selected on the dev split, never on test.
BEST_ACTOR_DATA_SOURCE=${BEST_ACTOR_DATA_SOURCE:-sokoban_dev}
case "$BEST_ACTOR_DATA_SOURCE" in test|*_test) echo "never select on the test split" >&2; exit 1 ;; esac
mkdir -p "$EXPERIMENT_DIR"

# verl is not imported as an installed package; it is a checkout, and it has to come
# first on PYTHONPATH so this fork wins over any other copy.
# Both layouts: the submodule at VAGEN/verl that the README creates, and a sibling
# checkout next to VAGEN. Probed for a file rather than the directory -- an uninitialised
# submodule leaves VAGEN/verl there but empty. Left unresolved this used to go on with
# VERL empty, which made hydra.searchpath "file:///verl/trainer/config" and failed later
# on something that does not mention verl.
# ★ A plain loop, not `VERL=${VERL:-$(...)}`. Under `set -e` a command substitution that
# exits non-zero kills the shell AT THE ASSIGNMENT, so the diagnostic below never ran: a
# clone without --recursive got exit 1 and no output at all, which is precisely the case
# the diagnostic exists for.
if [ -z "${VERL:-}" ]; then
    for d in "$V/verl" "$V/../verl"; do
        if [ -f "$d/verl/trainer/config/ppo_trainer.yaml" ]; then
            VERL=$(cd "$d" && pwd)
            break
        fi
    done
fi
if [ -z "$VERL" ]; then
    echo "verl not found at $V/verl or $V/../verl." >&2
    echo "Run: git submodule update --init --recursive   (or set VERL=/path/to/verl)" >&2
    exit 1
fi
export PYTHONPATH=${VERL:+$VERL:}$V${PYTHONPATH:+:$PYTHONPATH}
mapfile -t BASE < <(grep -vE '^\s*(#|$)' "$V/vagen/configs/training_defaults.flags" | sed "s|\$V|$V|g")

PYTHONUNBUFFERED=1 python3 -m vagen.training.main \
    --config-path="$V/vagen/configs" --config-name=vagen_multiturn \
    hydra.searchpath="[file://$VERL/verl/trainer/config]" \
    data.custom_cls.path="$V/vagen/training/dataset.py" \
    "${BASE[@]}" \
    actor_rollout_ref.rollout.full_determinism="$FULL_DETERMINISM" \
    actor_rollout_ref.actor.fsdp_config.full_determinism="$FULL_DETERMINISM" \
    actor_rollout_ref.ref.fsdp_config.full_determinism="$FULL_DETERMINISM" \
    critic.fsdp.full_determinism="$FULL_DETERMINISM" \
    data.train_files="$SCRIPTDIR/train_sokoban_wm_think_text.yaml" \
    data.val_files="[$SCRIPTDIR/test_sokoban_wm_think_text.yaml,$SCRIPTDIR/dev_sokoban_wm_think_text.yaml]" \
    ++trainer.best_actor_data_source="$BEST_ACTOR_DATA_SOURCE" \
    actor_rollout_ref.model.path="$MODEL" \
    critic.model.path="$MODEL" \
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
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.save_freq=40 \
    trainer.test_freq=20 \
    trainer.total_training_steps=401 \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.default_local_dir="$EXPERIMENT_DIR/verl_checkpoints" \
    trainer.rollout_data_dir="$EXPERIMENT_DIR/rollout_data" \
    trainer.validation_data_dir="$EXPERIMENT_DIR/validation" \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    "$@" \
    2>&1 | tee "$EXPERIMENT_DIR/run.log"
