# Sourced by training scripts whose data yaml scores <perception>/<prediction> with an LLM
# judge (state_reward.scorer: judge):   source scripts/start_judge.sh
#
# Starts scripts/launch_judge.sh in the background, waits until it is healthy and stops it
# when the training script exits. START_JUDGE=0 only waits, for a judge you run yourself.
# The yaml's judge_base_url (http://127.0.0.1:8123/v1) must point at the same port.

JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
JUDGE_PORT=${JUDGE_PORT:-8123}
_judge_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_judge_log=${JUDGE_LOG:-$_judge_root/exps/judge_${JUDGE_PORT}.log}
_judge_pid=
mkdir -p "$(dirname "$_judge_log")"

if [ "${START_JUDGE:-1}" = 1 ]; then
    echo "[judge] starting $JUDGE_MODEL on :$JUDGE_PORT, log -> $_judge_log"
    MODEL="$JUDGE_MODEL" PORT="$JUDGE_PORT" SEED="${SEED:-1}" TP="${JUDGE_TP:-4}" MEM="${JUDGE_MEM:-0.10}" \
        bash "$_judge_root/scripts/launch_judge.sh" >"$_judge_log" 2>&1 &
    _judge_pid=$!
    trap 'kill "$_judge_pid" 2>/dev/null || true; wait "$_judge_pid" 2>/dev/null || true' EXIT
fi

for _ in $(seq 1 90); do
    curl -sf -m 3 "http://127.0.0.1:$JUDGE_PORT/health" >/dev/null 2>&1 && break
    if [ -n "$_judge_pid" ] && ! kill -0 "$_judge_pid" 2>/dev/null; then
        echo "[judge] died during startup; see $_judge_log" >&2
        tail -n 80 "$_judge_log" >&2 || true
        exit 1
    fi
    sleep 10
done
curl -sf -m 3 "http://127.0.0.1:$JUDGE_PORT/health" >/dev/null || {
    echo "[judge] not healthy on :$JUDGE_PORT; see $_judge_log" >&2
    exit 1
}
echo "[judge] up on :$JUDGE_PORT"
