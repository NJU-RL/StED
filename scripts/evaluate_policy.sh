#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source pi05_lerobot/env.sh >/dev/null
if [[ "${1:-}" == "--help" ]]; then
  echo "Usage: SEED_OFFSET=... MODEL_DIR=... TASKS_CSV=task1,task2 bash scripts/evaluate_policy.sh"
  echo "Optional: INFERENCE_SEED, PORT, RUN_ROOT, EPISODES, MAX_STEPS, SERVER_GPU, CLIENT_GPU"
  exit 0
fi
: "${SEED_OFFSET:?Set SEED_OFFSET to the evaluation scene seed}"
MODEL_DIR="${MODEL_DIR:-$PI05_MODEL_DIR}"
TASKS_CSV="${TASKS_CSV:-handover_mic,lift_pot,move_pillbottle_pad,place_dual_shoes,place_fan,stamp_seal,turn_switch,place_bread_skillet,pick_diverse_bottles,place_a2b_left,place_a2b_right}"
PORT="${PORT:-6990}"
INFERENCE_SEED="${INFERENCE_SEED:-0}"
RUN_ROOT="${RUN_ROOT:-runs/robotwin/eval/seed${INFERENCE_SEED}}"
mkdir -p "$RUN_ROOT"
CUDA_VISIBLE_DEVICES="${SERVER_GPU:-0}" "$LEROBOT_PY"   pi05_lerobot/scripts/lerobot_pi05_policy_server.py   --ckpt_path "$MODEL_DIR" --host 127.0.0.1 --port "$PORT" --idle_timeout -1   >"$RUN_ROOT/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Wait for the model server to open its socket before starting the first task.
"$ROBOTWIN_PY" - "$PORT" "$server_pid" <<'PYREADY'
import os, socket, sys, time
port, pid = map(int, sys.argv[1:])
for _ in range(1800):
    os.kill(pid, 0)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    raise TimeoutError("Policy server did not start; see server.log")
PYREADY
IFS=',' read -r -a tasks <<< "$TASKS_CSV"
for task in "${tasks[@]}"; do
  "$ROBOTWIN_PY" pi05_lerobot/scripts/make_act_config.py \
    --task "$task" --port "$PORT" --output-dir "$RUN_ROOT/config" \
    --summary-dir "$RUN_ROOT/results" --episodes "${EPISODES:-30}" \
    --max-steps "${MAX_STEPS:-100}" --seed-offset "$SEED_OFFSET" \
    --inference-seed "$INFERENCE_SEED"
  CUDA_VISIBLE_DEVICES="${CLIENT_GPU:-0}" "$ROBOTWIN_PY" -m sted_robotwin.cli act     --config "$RUN_ROOT/config/pi05_lerobot_$task.yaml" --no-q
done
