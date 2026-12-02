#!/usr/bin/env bash
# navigation | evaluate Qwen2.5-VL-7B-Instruct served locally by vLLM
#
#   MODEL_PATH=/path/to/checkpoint bash examples/evaluate/navigation/vllm/eval_qwen25_vl_7b.sh [overrides...]
#
# Overrides go to examples/evaluate/navigation/config.yaml, e.g. envs.0.harness=no_concat.
# Results: <fileroot>/rollouts/<env>/<model name>, named from MODEL_PATH.
# Needs the navigation environment server: python -m vagen.envs.navigation.serve --port 8000

set -xeuo pipefail

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}
PORT=${PORT:-8311}
TP=${TP:-1}
MEM_FRACTION=${MEM_FRACTION:-0.55}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_IMAGES=${MAX_IMAGES:-16}
# ---- end user-adjustable ----

source "$(dirname "$0")/../../serve.sh"
require_env_server http://localhost:8000 "python -m vagen.envs.navigation.serve --port 8000"
serve_vllm

python3 -m vagen.evaluation --config "$(dirname "$0")/../config.yaml" \
    backends.openrouter.base_url="http://127.0.0.1:${PORT}/v1" \
    backends.openrouter.model="${MODEL_PATH}" \
    backends.openrouter.api_key=EMPTY \
    "$@"
