# Sourced by training scripts whose data yaml scores <perception>/<prediction> with an LLM
# judge (state_reward.scorer: judge):   source scripts/start_judge.sh
#
# Starts scripts/launch_judge.sh in the background, waits until it is healthy and stops it
# when the training script exits. To use a judge you run yourself (on any host), set
# START_JUDGE=0 and JUDGE_URL=http://host:port; it is only health-checked, briefly.
# JUDGE_URL (default http://127.0.0.1:$JUDGE_PORT, no /v1) is exported so the sourcing
# script can pass "${JUDGE_URL}/v1" to the yaml's judge_base_url.

JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
JUDGE_PORT=${JUDGE_PORT:-8123}
JUDGE_URL=${JUDGE_URL:-http://127.0.0.1:$JUDGE_PORT}
JUDGE_URL=${JUDGE_URL%/}
JUDGE_URL=${JUDGE_URL%/v1}
export JUDGE_URL
_judge_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_judge_log=${JUDGE_LOG:-$_judge_root/exps/judge_${JUDGE_PORT}.log}
_judge_pid=
_judge_tries=3  # an already-running judge should answer at once

if [ "${START_JUDGE:-1}" = 1 ]; then
    mkdir -p "$(dirname "$_judge_log")"
    echo "[judge] starting $JUDGE_MODEL on :$JUDGE_PORT, log -> $_judge_log"
    MODEL="$JUDGE_MODEL" PORT="$JUDGE_PORT" SEED="${SEED:-1}" TP="${JUDGE_TP:-4}" MEM="${JUDGE_MEM:-0.10}" \
        bash "$_judge_root/scripts/launch_judge.sh" >"$_judge_log" 2>&1 &
    _judge_pid=$!
    _judge_tries=90  # model download + load
    trap 'kill "$_judge_pid" 2>/dev/null || true; wait "$_judge_pid" 2>/dev/null || true' EXIT
fi

for _ in $(seq 1 "$_judge_tries"); do
    curl -sf -m 3 "$JUDGE_URL/health" >/dev/null 2>&1 && break
    if [ -n "$_judge_pid" ] && ! kill -0 "$_judge_pid" 2>/dev/null; then
        echo "[judge] died during startup; see $_judge_log" >&2
        tail -n 80 "$_judge_log" >&2 || true
        exit 1
    fi
    sleep 10
done
curl -sf -m 3 "$JUDGE_URL/health" >/dev/null || {
    echo "[judge] not healthy at $JUDGE_URL/health${_judge_pid:+; see $_judge_log}" >&2
    exit 1
}
echo "[judge] up at $JUDGE_URL"
