#!/usr/bin/env bash
# Train the Stays agent with Agent Lightning on this machine's GPU(s).
#   bash scripts/run_stays_agl.sh [--preset t4|ampere] [--steps N] [verl.key=value ...]
# Starts Ray, agl-server (gateway + store) and agl-controller (runs one StaysAgent process per task), then the
# verl trainer. Logs: $LOG_DIR/agl-server.log, $LOG_DIR/agl-controller.log; rollout log: agl_stays_rollouts.jsonl.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${AGL_PORT:-8181}"
KEY="${AGL_KEY:-stays-dev-key}"
LOG_DIR="${LOG_DIR:-$PWD/agl_logs}"
mkdir -p "$LOG_DIR"
export PYTHONPATH="$HERE:${PYTHONPATH:-}"         # the controller imports agl_stays_agent from here

MODEL="$(python "$HERE/train_stays_agl.py" --which-model "$@")"   # also exits here if there is no GPU

cleanup() {
    pkill -f agl-server 2>/dev/null || true
    pkill -f agl-controller 2>/dev/null || true
    ray stop --force >/dev/null 2>&1 || true
}
cleanup
trap cleanup EXIT INT TERM

ray start --head --disable-usage-stats >"$LOG_DIR/ray.log" 2>&1

agl-server port="$PORT" key="$KEY" default_proxy.model_name="$MODEL" hydra.run.dir="$LOG_DIR/server" \
    >"$LOG_DIR/agl-server.log" 2>&1 &
for _ in $(seq 1 60); do curl -sf "http://localhost:$PORT/healthz" >/dev/null && break; sleep 1; done

agl-controller runner_type=local agl_server.url="http://localhost:$PORT" agl_server.key="$KEY" \
    local_runner.poll_interval=2 hydra.run.dir="$LOG_DIR/controller" \
    >"$LOG_DIR/agl-controller.log" 2>&1 &

python "$HERE/train_stays_agl.py" --agl-base-url "http://localhost:$PORT" --agl-key "$KEY" "$@"
