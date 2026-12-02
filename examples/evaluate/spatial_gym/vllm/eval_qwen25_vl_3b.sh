#!/usr/bin/env bash
# spatial_gym | evaluate Qwen2.5-VL-3B-Instruct served locally by vLLM
#
#   MODEL_PATH=/path/to/checkpoint bash examples/evaluate/spatial_gym/vllm/eval_qwen25_vl_3b.sh [overrides...]
#
# Overrides go to examples/evaluate/spatial_gym/config_1room.yaml, e.g. envs.0.harness=no_concat.
# Results: <fileroot>/rollouts/<env>/<model name>, named from MODEL_PATH.
# Needs the room dataset: hf download yw12356/spatial_gym_dataset --repo-type dataset \
#     --local-dir vagen/envs/spatial_gym/room_data

set -xeuo pipefail

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}
PORT=${PORT:-8311}
TP=${TP:-1}
MEM_FRACTION=${MEM_FRACTION:-0.55}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_IMAGES=${MAX_IMAGES:-16}
# ---- end user-adjustable ----

source "$(dirname "$0")/../../serve.sh"
serve_vllm

python3 -m vagen.evaluation --config "$(dirname "$0")/../config_1room.yaml" \
    backends.openrouter.base_url="http://127.0.0.1:${PORT}/v1" \
    backends.openrouter.model="${MODEL_PATH}" \
    backends.openrouter.api_key=EMPTY \
    "$@"
