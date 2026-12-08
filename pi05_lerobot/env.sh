#!/usr/bin/env bash

PI05_LEROBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(dirname "$PI05_LEROBOT_ROOT")"
REPO_ROOT="$(dirname "$RELEASE_ROOT")"

export PI05_MODEL_DIR="${PI05_MODEL_DIR:-$RELEASE_ROOT/checkpoints/baselines/RoboTwin2.0_Pi05_9task}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

if [[ -x "$PI05_LEROBOT_ROOT/.venv/bin/python" ]]; then
  export LEROBOT_PY="${LEROBOT_PY:-$PI05_LEROBOT_ROOT/.venv/bin/python}"
else
  export LEROBOT_PY="${LEROBOT_PY:-$(command -v python3)}"
fi

export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$RELEASE_ROOT/RoboTwin}"
export VLA_EVAL_BRIDGE_ROOT="${VLA_EVAL_BRIDGE_ROOT:-$RELEASE_ROOT/vla_eval_bridge}"
if [[ -x "$RELEASE_ROOT/.venv/bin/python" ]]; then
  export ROBOTWIN_PY="${ROBOTWIN_PY:-$RELEASE_ROOT/.venv/bin/python}"
else
  export ROBOTWIN_PY="${ROBOTWIN_PY:-$(command -v python3)}"
fi

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$PI05_LEROBOT_ROOT/datasets}"

if [[ ":${PYTHONPATH:-}:" != *":$RELEASE_ROOT:"* ]]; then
  export PYTHONPATH="$RELEASE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "[pi05_lerobot] PI05_MODEL_DIR=$PI05_MODEL_DIR"
echo "[pi05_lerobot] LEROBOT_PY=$LEROBOT_PY"
echo "[pi05_lerobot] ROBOTWIN_ROOT=$ROBOTWIN_ROOT"
