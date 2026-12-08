#!/usr/bin/env bash
# Stop the server that ./start.sh started and remove its container, freeing its GPU memory. The server gets
# STOP_TIMEOUT seconds (default 30) to shut down; requests still running are cut off (it does not drain them), so
# stop.sh says when there are any.
# Usage: ./stop.sh      Env: CONTAINER_NAME, PORT (see scripts/config.sh), STOP_TIMEOUT
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

stop_proxy() {
  if [[ -f "$PROXY_PID_FILE" ]]; then
    local pid
    pid=$(cat "$PROXY_PID_FILE" 2>/dev/null || true)
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      log "Stopping qwen4_consensus_proxy (PID $pid)"
      kill "$pid" 2>/dev/null || true
      for _ in 1 2 3 4 5; do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PROXY_PID_FILE"
  fi
}
stop_proxy

# Distinguish a Docker daemon failure from an absent container; match literal container name.
names=$(docker ps -a --format '{{.Names}}') || die "cannot query docker daemon"
if ! printf '%s\n' "$names" | grep -Fxq -- "$CONTAINER_NAME"; then
  log "No container named $CONTAINER_NAME: nothing to stop"
  exit 0
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == true ]]; then
  IFS=$'\t' read -r live_host live_port < <(live_endpoint)
  api_host="$live_host"; [[ "$live_host" == 0.0.0.0 || "$live_host" == "::" ]] && api_host=127.0.0.1
  [[ "$api_host" == *:* ]] && api_host="[$api_host]"
  auth_args=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || auth_args=(-H "Authorization: Bearer $TENSORFOLD_API_KEY")
  busy=$(curl -s --max-time 3 ${auth_args[@]+"${auth_args[@]}"} "http://$api_host:$live_port/metrics" 2>/dev/null |
         awk '$1 ~ /^(tensorfold:)?(num_)?requests_running(\{|$)/ { printf "%d\n", $2; exit }' || true)
  if [[ ! "$busy" =~ ^[0-9]+$ ]]; then
    busy=$(curl -s --max-time 3 ${auth_args[@]+"${auth_args[@]}"} "http://$api_host:$live_port/health" 2>/dev/null |
           python3 -c 'import json,sys; h=json.load(sys.stdin); n=h.get("running", h.get("requests_running", (h.get("live") or {}).get("running", 0))); print(n if type(n) is int and n >= 0 else 0)' 2>/dev/null || echo 0)
  fi
  [[ "$busy" =~ ^[0-9]+$ ]] || busy=0   # what /health answers is data: only a plain number reaches the arithmetic below
  (( busy == 0 )) || warn "$busy request(s) still running will be cut off"
  log "Stopping $CONTAINER_NAME (up to ${STOP_TIMEOUT:-30}s)"
  docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null
fi
docker rm -f "$CONTAINER_NAME" >/dev/null
log "Stopped and removed $CONTAINER_NAME; its GPU memory is free again"
