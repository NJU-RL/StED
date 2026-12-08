#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source pi05_lerobot/env.sh >/dev/null
STAGE="${1:---help}"
[[ $# -eq 0 ]] || shift
CLIENT_PY="${STED_ROBOTWIN_PYTHON:-$ROBOTWIN_PY}"
case "$STAGE" in
  search) exec "$CLIENT_PY" -m sted_robotwin.cli search --config "${CONFIG:-configs/pi05_mcts_11task_formal.yaml}" "$@" ;;
  train-q) exec "$CLIENT_PY" -m sted_robotwin.cli train-value --config "${CONFIG:-configs/q_mcts_finetune.yaml}" "$@" ;;
  serve-policy) exec "$LEROBOT_PY" pi05_lerobot/scripts/lerobot_pi05_policy_server.py --ckpt_path "$PI05_MODEL_DIR" --host 127.0.0.1 --port "${STED_ROBOTWIN_PROPOSAL_PORT:-6144}" --idle_timeout -1 "$@" ;;
  serve-q) exec "$CLIENT_PY" -u scripts/serve_q_training_images.py --host 127.0.0.1 --port 7540 "$@" ;;
  act) exec "$CLIENT_PY" -m sted_robotwin.cli act "$@" ;;
  -h|--help|help)
    cat <<'EOF'
Usage: bash scripts/run.sh STAGE [options]
Stages: search, train-q, serve-policy, serve-q, act
Set CONFIG to override the stage's YAML template.
Set ROBOTWIN_PY / LEROBOT_PY to select the two Python environments.
EOF
    ;;
  *) echo "Unknown stage: $STAGE. Use --help." >&2; exit 2 ;;
esac
