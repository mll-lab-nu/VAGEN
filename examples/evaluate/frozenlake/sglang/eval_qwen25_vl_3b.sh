#!/usr/bin/env bash
# frozenlake | evaluate Qwen2.5-VL-3B-Instruct served locally by SGLang
#
#   MODEL_PATH=/path/to/checkpoint bash examples/evaluate/frozenlake/sglang/eval_qwen25_vl_3b.sh [overrides...]
#
# Overrides go to examples/evaluate/frozenlake/config.yaml, e.g. envs.0.harness=no_concat.
# Results: <fileroot>/rollouts/<env>/<model name>, named from MODEL_PATH.

set -xeuo pipefail

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}
PORT=${PORT:-30000}
DP=${DP:-1}
TP=${TP:-1}
MEM_FRACTION=${MEM_FRACTION:-0.80}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
# ---- end user-adjustable ----

source "$(dirname "$0")/../../serve.sh"
serve_sglang

python3 -m vagen.evaluation --config "$(dirname "$0")/../config.yaml" \
    backends.openrouter.base_url="http://127.0.0.1:${PORT}/v1" \
    backends.openrouter.model="${MODEL_PATH}" \
    backends.openrouter.api_key=EMPTY \
    "$@"
