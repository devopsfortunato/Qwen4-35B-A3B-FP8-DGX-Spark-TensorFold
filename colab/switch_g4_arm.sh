#!/usr/bin/env bash
# Cleanly switch a Google Colab G4 (RTX PRO 6000 96 GB) instance between A/B arms:
#   stock -> Direct tensorfold-native on 127.0.0.1:8888 (model: Qwen4-35B-A3B-FP8)
#   ours  -> tensorfold-native on 127.0.0.1:8889 + qwen4_consensus_proxy on 127.0.0.1:8888
#
# Modes:
#   1. Directly inside Colab G4 terminal/cells (default, REMOTE=0):
#        bash colab/switch_g4_arm.sh stock
#        bash colab/switch_g4_arm.sh ours
#   2. From your local/Spark Docker host over Colab CLI SSH tunnel (REMOTE=1):
#        REMOTE=1 SESSION=qwen4 bash colab/switch_g4_arm.sh stock
#        REMOTE=1 SESSION=qwen4 bash colab/switch_g4_arm.sh ours
set -euo pipefail

ARM="${1:?Usage: $0 <stock|ours>}"
[[ "$ARM" == stock || "$ARM" == ours ]] || { echo "Unknown arm: $ARM (expected stock or ours)" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE="${REMOTE:-0}"

if [[ "$REMOTE" != 1 ]]; then
  exec bash "$SCRIPT_DIR/qwen4_colab_g4.sh" "start-${ARM}"
fi

# --- Remote mode over `colab ssh --proxy-mode` (mirrors lotar/inkling-2-mini-rtx) ---
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="${SESSION:-qwen4}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_REPO="${REMOTE_REPO:-/content/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold}"
LOCAL_PORT="${LOCAL_PORT:-8888}"
REMOTE_PORT="${REMOTE_PORT:-8888}"
TUNNEL_PID_FILE="$SCRIPT_DIR/.tunnel.pid"

command -v "$COLAB_BIN" >/dev/null 2>&1 || { echo "colab CLI not found at $COLAB_BIN (set COLAB_BIN=...)" >&2; exit 1; }

if [[ -f "$TUNNEL_PID_FILE" ]]; then
  kill "$(cat "$TUNNEL_PID_FILE")" 2>/dev/null || true
  rm -f "$TUNNEL_PID_FILE"
fi

SSH_OPTS=(
  -F /dev/null
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o LogLevel=ERROR
  -o ConnectTimeout=30
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${SSH_KEY}"
  -i "$SSH_KEY"
)

if [[ "$ARM" == ours ]]; then
  echo "[switch-g4] Syncing proxy/qwen4_consensus_proxy.py to remote Colab session '${SESSION}'..."
  # shellcheck disable=SC2029
  ssh "${SSH_OPTS[@]}" root@colab "mkdir -p '${REMOTE_REPO}/proxy' && cat > '${REMOTE_REPO}/proxy/qwen4_consensus_proxy.py' && chmod +x '${REMOTE_REPO}/proxy/qwen4_consensus_proxy.py'" \
    < "$REPO_ROOT/proxy/qwen4_consensus_proxy.py"
fi

echo "[switch-g4] Switching remote Colab G4 session '${SESSION}' to arm '${ARM}'..."
# shellcheck disable=SC2029
ssh "${SSH_OPTS[@]}" root@colab "cd '${REMOTE_REPO}' && bash colab/qwen4_colab_g4.sh 'start-${ARM}'"

echo "[switch-g4] Opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> colab:127.0.0.1:${REMOTE_PORT}..."
ssh "${SSH_OPTS[@]}" -N -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" root@colab &
echo $! > "$TUNNEL_PID_FILE"
sleep 3
curl -sf --max-time 5 "http://127.0.0.1:${LOCAL_PORT}/health" && echo
echo "[switch-g4] Tunnel LIVE (PID $(cat "$TUNNEL_PID_FILE")): http://127.0.0.1:${LOCAL_PORT}/v1 (arm=${ARM})"
