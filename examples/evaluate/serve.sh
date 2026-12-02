# Sourced by the eval launchers: start a local OpenAI-compatible model server in the
# background, wait until it answers and stop it when the launcher exits.
#
#   serve_sglang | serve_vllm      read MODEL_PATH PORT TP MEM_FRACTION MAX_MODEL_LEN
#                                  (+ DP, SEED for sglang; MAX_IMAGES for vllm)
#   require_env_server URL HOW     fail early if an environment server is not running

_server_log=${SERVER_LOG:-${TMPDIR:-/tmp}/vagen_server_${PORT}.log}

serve_sglang() {
    echo "[server] starting SGLang on :$PORT, log -> $_server_log"
    python3 -m sglang.launch_server --host 0.0.0.0 --port "$PORT" --model-path "$MODEL_PATH" \
        --dp-size "${DP:-1}" --tp "$TP" --mem-fraction-static "$MEM_FRACTION" \
        --context-length "$MAX_MODEL_LEN" --random-seed "${SEED:-1}" \
        --enable-deterministic-inference --trust-remote-code --log-level warning \
        >"$_server_log" 2>&1 &
    _wait_for_server $!
}

serve_vllm() {
    command -v ninja >/dev/null || { echo "ninja not found: pip install ninja" >&2; exit 1; }
    echo "[server] starting vLLM on :$PORT, log -> $_server_log"
    # VLLM_REASONING_CONFIG, if set, is passed as --reasoning-config.
    python3 -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --port "$PORT" \
        --tensor-parallel-size "$TP" --gpu-memory-utilization "$MEM_FRACTION" \
        --max-model-len "$MAX_MODEL_LEN" --enforce-eager \
        --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
        ${VLLM_REASONING_CONFIG:+--reasoning-config "$VLLM_REASONING_CONFIG"} \
        >"$_server_log" 2>&1 &
    _wait_for_server $!
}

_wait_for_server() {
    _server_pid=$1
    trap 'kill "$_server_pid" 2>/dev/null || true; wait "$_server_pid" 2>/dev/null || true' EXIT
    for _ in $(seq 1 180); do
        curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "[server] up"; return 0; }
        kill -0 "$_server_pid" 2>/dev/null || break
        sleep 10
    done
    echo "[server] did not come up; last lines of $_server_log:" >&2
    tail -n 80 "$_server_log" >&2 || true
    exit 1
}

require_env_server() {
    curl -sf -m 3 "$1" >/dev/null 2>&1 || curl -sf -m 3 "$1/health" >/dev/null 2>&1 || {
        echo "no environment server at $1; start one first: $2" >&2
        exit 1
    }
}
