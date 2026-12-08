#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-FP8 with TensorFold's Zig engine on one DGX Spark: runs scripts/prepare.sh when the image or the
# checkpoint check is not current, launches tensorfold-native serve on port 8888 with the DFlash2 draft model
# (RadixArk/Qwen4-35B-A3B-Dflash2), waits until the OpenAI API answers, then runs a smoke test.
# Stop it with ./stop.sh.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                         # 1,048,576-token window, 4 streams, 12 GiB cache, fp8 KV, BF16 ngram PLE, DFlash2
#   ./start.sh restart                 # stop, then start again; the new arguments are checked before stopping
#   PRESET=512k ./start.sh restart     # 512K x 4 + 36 GiB prompt cache (best multi-session concurrent TTFT)
#   PRESET=1m-2x ./start.sh restart    # 1M x 2 + 36 GiB prompt cache (full 1M window for 1-2 heavy sessions)
#   ./start.sh restart --parallel 1 --context 262144
#   CONTEXT=262144 ./start.sh restart  # a shorter window leaves memory for more streams or the prompt cache
#   PARALLEL=2 KV_DTYPE=bf16 ./start.sh restart  # exact BF16 KV cache (~97 GiB at 1M window)
#   BF16_NGRAM=0 ./start.sh restart    # use bundled FP8 PLE instead of BF16 ngram overlay (~56 GiB disk)
#   DRAFTS=0 ./start.sh restart        # no drafter (--no-drafts)
#   PROXY=1 ./start.sh restart         # enable qwen4_consensus_proxy on PORT (engine on 127.0.0.1:ENGINE_PORT)
#   DRY_RUN=1 ./start.sh               # print the docker command and exit
# Extra arguments go to tensorfold-native serve after the defaults, so they win.
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving  PRESET (default | 512k | 1m-2x), CONTEXT, PARALLEL, MAX_TOKENS, THINKING, REASONING_EFFORT,
#            THINKING_BUDGET, THINKING_RESERVE, LOOP_GUARD, TOOL_THINK_CLOSE, PROMPT_CACHE_GIB, DRAFTS, DRAFTER,
#            KV_DTYPE, BF16_NGRAM, VISION, VISION_URLS, VISION_MAX_IMAGES, VISION_IMAGE_TOKENS,
#            TEMPERATURE, TOP_P, TOP_K, SERVED_NAME, HOST, PORT, PROXY, ENGINE_PORT
#   files    MODEL_DIR, BF16_NGRAM_RAW_DIR, BF16_NGRAM_DIR, DRAFTER_DIR, KERNEL_CACHE, STATE_DIR
#   image    IMAGE, TF_REPO, TF_REF, ZIG_VERSION, BASE_IMAGE, RUNTIME_BASE_IMAGE, HF_CONTAINER_REPO,
#            PREBUILT_IMAGE, BUILD_LOCAL, NATIVE_FP_DECODE, CONTAINER_NAME
#   setup    PREPARE (auto | 1 | 0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, MEM_NEED_GIB, MEM_CHECK=0
#   engine   every TENSORFOLD_*, TF_FLASHNEXT_*, TF_REASONING_*, TF_TOOL_CALL_* and TF_KPROF* variable goes into the
#            container (TENSORFOLD_API_KEY by name only)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage; exit 0; }; done

[[ "$PRESET" =~ ^(default|512k|1m-2x)$ ]] || die "PRESET is default, 512k or 1m-2x, not $PRESET"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT is a token count up to 1048576 (the model's window), not $CONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS is a token count, not $MAX_TOKENS"
for v in THINKING DRAFTS VISION VISION_URLS LOOP_GUARD TOOL_THINK_CLOSE BF16_NGRAM PROXY; do [[ "${!v}" =~ ^[01]$ ]] || die "$v is 0 or 1, not ${!v}"; done
if [[ "$PROXY" == 1 ]]; then
  [[ "$ENGINE_PORT" =~ ^[1-9][0-9]*$ && "$ENGINE_PORT" -le 65535 ]] || die "ENGINE_PORT is a TCP port 1-65535, not $ENGINE_PORT"
  [[ -f ./proxy/qwen4_consensus_proxy.py ]] || die "PROXY=1 requires proxy/qwen4_consensus_proxy.py"
fi
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(minimal|low|medium|high|xhigh|max)$ ]] ||
  die "REASONING_EFFORT is minimal, low, medium, high, xhigh or max, not $REASONING_EFFORT"
[[ -z "$THINKING_BUDGET" || "$THINKING_BUDGET" =~ ^[1-9][0-9]*$ ]] || die "THINKING_BUDGET is a positive token count, not $THINKING_BUDGET"
[[ -z "$THINKING_RESERVE" || "$THINKING_RESERVE" =~ ^[1-9][0-9]*$ ]] || die "THINKING_RESERVE is a positive token count, not $THINKING_RESERVE"
[[ -z "$PROMPT_CACHE_GIB" || "$PROMPT_CACHE_GIB" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "PROMPT_CACHE_GIB is a non-negative number of GiB, not $PROMPT_CACHE_GIB"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(--context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
            --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K")
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
[[ -z "$THINKING_BUDGET" ]] || SERVE_ARGS+=(--thinking-budget "$THINKING_BUDGET")
[[ -z "$THINKING_RESERVE" ]] || SERVE_ARGS+=(--thinking-reserve "$THINKING_RESERVE")
[[ "$LOOP_GUARD" == 1 ]] && SERVE_ARGS+=(--loop-guard)
[[ "$TOOL_THINK_CLOSE" == 1 ]] && SERVE_ARGS+=(--tool-think-close)
[[ -z "$PROMPT_CACHE_GIB" ]] || SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
if [[ "$DRAFTS" != 1 ]]; then SERVE_ARGS+=(--no-drafts)
elif [[ "$DRAFTER" == dflash2 ]]; then SERVE_ARGS+=(--drafter "$DRAFTER_MOUNT"); fi
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision)
  [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  [[ -z "$VISION_MAX_IMAGES" ]] || SERVE_ARGS+=(--vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$VISION_IMAGE_TOKENS" ]] || SERVE_ARGS+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
fi
[[ "$KV_DTYPE" =~ ^(bf16|fp8)$ ]] || die "KV_DTYPE is bf16 or fp8, not $KV_DTYPE"
SERVE_ARGS+=(--kv-cache "$KV_DTYPE")
USER_ARGS=("$@")
has_flag() {
  local flag=$1 i
  for (( i = 0; i < ${#USER_ARGS[@]}; i++ )); do
    [[ "${USER_ARGS[i]}" == "$flag" ]] && return 0
  done
  return 1
}
arg_value() {
  local flag=$1 value="" i
  local -a all=("${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}
EFF_HOST=$(arg_value --host); [[ -n "$EFF_HOST" ]] || EFF_HOST="$HOST"
EFF_PORT=$(arg_value --port); [[ -n "$EFF_PORT" ]] || EFF_PORT="$PORT"
EFF_NAME=$(arg_value --name); [[ -n "$EFF_NAME" ]] || EFF_NAME="$SERVED_NAME"
EFF_CTX=$(arg_value --context)
EFF_PAR=$(arg_value --parallel)
EFF_KV=$(arg_value --kv-cache)
EFF_CACHE=$(arg_value --prompt-cache-gib)
EFF_D2=$DFLASH2; has_flag --no-drafts && EFF_D2=0
AUTH_CURL=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || AUTH_CURL=(-H "Authorization: Bearer $TENSORFOLD_API_KEY")
API_HOST="$EFF_HOST"; [[ "$EFF_HOST" == 0.0.0.0 || "$EFF_HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$EFF_PORT"
CONTAINER_HOST="$HOST"
CONTAINER_PORT="$PORT"
ENGINE_URL="$URL"
if [[ "$PROXY" == 1 ]]; then
  (( ENGINE_PORT != EFF_PORT )) || die "PROXY=1 requires ENGINE_PORT ($ENGINE_PORT) != PORT ($EFF_PORT)"
  has_flag --host && die "PROXY=1 does not support overriding --host via extra args; set HOST= instead"
  has_flag --port && die "PROXY=1 does not support overriding --port via extra args; set PORT= / ENGINE_PORT= instead"
  CONTAINER_HOST="127.0.0.1"
  CONTAINER_PORT="$ENGINE_PORT"
  ENGINE_URL="http://127.0.0.1:$ENGINE_PORT"
fi

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  Mia'"'"'s TensorFold Start Script%s\n' "$M" "$R"
printf '%s  %s · %s at once · %s-token window · %s KV · %s GiB cache · %s PLE · drafts %s · proxy %s · port %s%s\n\n' "$D" "$MODEL_LABEL" \
  "$EFF_PAR" "$EFF_CTX" "$EFF_KV" "${EFF_CACHE:-auto}" "$( [[ "$BF16_NGRAM" == 1 ]] && echo BF16 || echo FP8 )" "$( [[ "$EFF_D2" == 1 ]] && echo DFlash2 || echo off )" "$( [[ "$PROXY" == 1 ]] && echo "on (:${ENGINE_PORT}->:${EFF_PORT})" || echo off )" "$EFF_PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
if (( ! DRY )); then
  mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
  exec 8>"$STATE_DIR/start.lock"
  flock -n 8 || die "another ./start.sh is already running; wait for it or stop it"
else
  log "DRY_RUN=1: printing the docker command; nothing is created, stopped, or started"
fi

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $EFF_PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and checkpoint"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (patches $(image_hash)) and $MODEL_DIR"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }
have_image=1
docker image inspect "$IMAGE" >/dev/null 2>&1 || { have_image=0; missing "image $IMAGE missing: $why build it"; }
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
fi
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)
[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model-00001-of-00033.safetensors" ]] || missing "$MODEL_DIR holds no Qwen4-35B-A3B-FP8 checkpoint: set MODEL_DIR"
if ! shadow_err=$(check_no_shadows); then missing "$shadow_err"; fi
MODEL_MOUNTS=(-v "$MODEL_DIR":"$MODEL_MOUNT":ro)
SERVE_MODEL_HOST_DIR="$MODEL_DIR"
if [[ "$BF16_NGRAM" == 1 ]]; then
  [[ -f "$BF16_NGRAM_DIR/config.json" && -f "$BF16_NGRAM_DIR/$BF16_NGRAM_EXTRACTED11_NAME" ]] ||
    missing "$BF16_NGRAM_DIR holds no BF16 ngram overlay: run scripts/prepare.sh or set BF16_NGRAM=0"
  _m_real=$(readlink -f "$MODEL_DIR")
  _ng_real=$(readlink -f "$BF16_NGRAM_RAW_DIR")
  MODEL_MOUNTS=(
    -v "$_m_real":"$_m_real":ro
    -v "$_ng_real":"$_ng_real":ro
    -v "$BF16_NGRAM_DIR":"$MODEL_MOUNT":ro
  )
  SERVE_MODEL_HOST_DIR="$BF16_NGRAM_DIR"
fi
DRAFT_MOUNT=()
if [[ "$DFLASH2" == 1 ]]; then
  [[ -f "$DRAFTER_DIR/config.json" && -f "$DRAFTER_DIR/$DRAFTER_NAME" ]] ||
    missing "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_NAME): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTS=0"
  DRAFT_MOUNT=(-v "$DRAFTER_DIR":"$DRAFTER_MOUNT":ro)
fi

step 2 "Checks: arguments, previous server, port, memory"
if (( ! DRY && have_image )); then
  code=0
  args_err=""
  args_err=$(docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"} \
    2>&1 >/dev/null) || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' <<< "$args_err"; then
    printf '%s\n' "$args_err" >&2; die "tensorfold-native serve rejects these arguments; nothing was changed"
  fi
elif (( DRY )); then
  log "DRY_RUN: skipped container argument check (no container started)"
fi
need_gib=${MEM_NEED_GIB:-$(mem_need_gib "$EFF_CTX" "$EFF_PAR" "$EFF_KV" "$EFF_D2")}
total_ram_gb=$(awk '/^MemTotal:/ {print int($2 / 1048576)}' /proc/meminfo)
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)   # not free(1): its row labels are translated
est_avail_gb=$avail_gb
if running; then
  # When restarting over a live container on GB10 UMA, CUDA device allocations appear in nvidia-smi rather than ps rss.
  live_pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|' || true)
  live_rss_gb=0
  live_gpu_gb=0
  if [[ -n "$live_pids" ]]; then
    live_rss_gb=$(ps -p "${live_pids//|/,}" -o rss= 2>/dev/null | awk '{s+=$1} END {print int(s / 1048576)}' || echo 0)
    live_gpu_gb=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
      awk -F', *' -v re="^($live_pids)$" '$1 ~ re && $2 ~ /^[0-9]+$/ { s += $2 } END { print int(s / 1024) }' || echo 0)
  fi
  est_avail_gb=$(( avail_gb + live_rss_gb + live_gpu_gb ))
  (( est_avail_gb > total_ram_gb )) && est_avail_gb=$total_ram_gb
fi
if (( need_gib > total_ram_gb )); then
  msg="${EFF_PAR} windows of ${EFF_CTX} tokens ($EFF_KV KV) need ~${need_gib} GiB, exceeding total physical memory (${total_ram_gb} GiB); existing server left untouched"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg"; fi
elif (( est_avail_gb < need_gib )); then
  msg="only ${est_avail_gb} GiB memory available after stop; ${EFF_PAR} windows of ${EFF_CTX} tokens ($EFF_KV KV) need ~${need_gib} GiB (MemAvailable)"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi
# Detect any existing listener conflicting with (want_host, want_port), canonicalizing IPv4/IPv6 via ipaddress.
# Ownership exclusion uses PID membership when ss reports pid= (never falling back to bind equality if docker top
# returned no PIDs), and otherwise requires exact (family, canonical_ip, scope, port) equality without unwrapping
# IPv4-mapped IPv6. Conflict detection applies IPv4-mapped and wildcard overlap separately.
find_port_conflict() {
  local want_host=$1 want_port=$2 skip_host=${3:-} skip_port=${4:-} skip_pids=${5:-}
  local ss_out
  ss_out=$(ss -ltnpH "sport = :$want_port" 2>/dev/null || ss -ltnH "sport = :$want_port" 2>/dev/null || true)
  [[ -n "$ss_out" ]] || return 1
  python3 -I -c '
import ipaddress, re, sys

want_host, want_port, skip_host, skip_port, skip_pids_raw = sys.argv[1:6]
skip_pids = {p for p in re.split(r"[|,\s]+", skip_pids_raw.strip()) if p.isdigit()}

def parse_addr(addr: str, unwrap_mapped: bool):
    a = addr.strip()
    if a.startswith("[") and a.endswith("]"):
        a = a[1:-1]
    scope = ""
    if "%" in a:
        a, scope = a.split("%", 1)
        scope = scope.lower()
    if a in ("", "*"):
        return (0, "*", "")
    try:
        ip = ipaddress.ip_address(a)
        if unwrap_mapped and isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
            scope = ""
        return (ip.version, str(ip), scope)
    except ValueError:
        return (-1, a.lower(), scope)

def is_wildcard(parsed) -> bool:
    fam, val, _ = parsed
    return fam == 0 or (fam == 4 and val == "0.0.0.0") or (fam == 6 and val == "::")

def overlaps(a, b) -> bool:
    if a == b:
        return True
    if a[0] == 0 or b[0] == 0:
        return True
    # Conservative dual-stack wildcard overlap: 0.0.0.0 / :: can collide with :: / v4 when IPV6_V6ONLY=0.
    if is_wildcard(a) and is_wildcard(b):
        return True
    if (a[0] == 6 and a[1] == "::") or (b[0] == 6 and b[1] == "::"):
        return True
    if (a[0] == 4 and a[1] == "0.0.0.0" and b[0] == 4) or (b[0] == 4 and b[1] == "0.0.0.0" and a[0] == 4):
        return True
    return False

wh_cmp = parse_addr(want_host, True)
sh_own = parse_addr(skip_host, False) if skip_port else None
conflicts = []
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    cols = line.split()
    if len(cols) < 4:
        continue
    local = cols[3]
    if ":" not in local:
        continue
    laddr, lport = local.rsplit(":", 1)
    if lport != want_port:
        continue
    lh_own = parse_addr(laddr, False)
    lh_cmp = parse_addr(laddr, True)
    line_pids = set(re.findall(r"\bpid=(\d+)\b", line))
    # Exclude ONLY the live container'\''s own listener: if ss reported any pid=, require skip_pids membership
    # (never fall back to address equality when docker top returned empty); if ss hid PIDs, require exact
    # (family, canonical_ip, scope) equality without unwrapping IPv4-mapped IPv6.
    if skip_port and lport == skip_port:
        if line_pids:
            if skip_pids and line_pids <= skip_pids:
                continue
        elif sh_own == lh_own:
            continue
    if overlaps(wh_cmp, lh_cmp):
        conflicts.append(line)
if conflicts:
    print("\n".join(conflicts))
    sys.exit(0)
sys.exit(1)
' "$want_host" "$want_port" "$skip_host" "$skip_port" "$skip_pids" <<< "$ss_out"
}
_live_host=""
live_port=""
_live_pids=""
if running; then
  IFS=$'\t' read -r _live_host live_port < <(live_endpoint)
  _live_pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd',' || true)
fi
_live_proxy_pid=""
if [[ -f "$PROXY_PID_FILE" ]]; then
  _cand_pid=$(cat "$PROXY_PID_FILE" 2>/dev/null || true)
  if [[ "$_cand_pid" =~ ^[0-9]+$ ]] && kill -0 "$_cand_pid" 2>/dev/null; then
    _live_proxy_pid="$_cand_pid"
  fi
fi
_skip_host="$_live_host"
_skip_port="$live_port"
_skip_pids="$_live_pids"
if [[ -n "$_live_proxy_pid" ]]; then
  _skip_host="$EFF_HOST"
  _skip_port="$EFF_PORT"
  _skip_pids="${_skip_pids:+${_skip_pids},}${_live_proxy_pid}"
fi
if conflict=$(find_port_conflict "$EFF_HOST" "$EFF_PORT" "$_skip_host" "$_skip_port" "$_skip_pids"); then
  if (( DRY )); then log "DRY_RUN: $EFF_HOST:$EFF_PORT conflicts with existing listener: $conflict"
  else die "$EFF_HOST:$EFF_PORT is already in use; existing server left untouched: $conflict"; fi
fi
if [[ "$PROXY" == 1 ]]; then
  if conflict=$(find_port_conflict "$CONTAINER_HOST" "$CONTAINER_PORT" "$_live_host" "$live_port" "$_live_pids"); then
    if (( DRY )); then log "DRY_RUN: $CONTAINER_HOST:$CONTAINER_PORT conflicts with existing listener: $conflict"
    else die "$CONTAINER_HOST:$CONTAINER_PORT (ENGINE_PORT) is already in use; existing server left untouched: $conflict"; fi
  fi
fi
stopped=0
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh; stopped=1
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh; stopped=1
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -Fxq -- "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if (( stopped )); then
  avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( avail_gb < need_gib )); then
    msg="only ${avail_gb} GiB memory available after stopping $CONTAINER_NAME; ${EFF_PAR} windows of ${EFF_CTX} tokens ($EFF_KV KV) need ~${need_gib} GiB (MemAvailable)"
    if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
  fi
fi
if (( ! DRY )) && conflict=$(find_port_conflict "$EFF_HOST" "$EFF_PORT"); then
  die "$EFF_HOST:$EFF_PORT is already in use: $conflict"
fi
if (( ! DRY )) && [[ "$PROXY" == 1 ]] && conflict=$(find_port_conflict "$CONTAINER_HOST" "$CONTAINER_PORT"); then
  die "$CONTAINER_HOST:$CONTAINER_PORT (ENGINE_PORT) is already in use: $conflict"
fi
log "Arguments OK, port $EFF_PORT free, ${avail_gb} GiB memory available (this window needs ~$need_gib at start)"

ENV_ARGS=()
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF_FLASHNEXT|TF_REASONING|TF_TOOL_CALL)_[A-Z0-9_]+=|^TF_KPROF(_[A-Z0-9_]+)?=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 3 "Launch: container $CONTAINER_NAME"
if (( ! DRY )) && [[ "$BF16_NGRAM" == 1 ]]; then
  # Drop page-cached BF16 ngram shards from first-run download/hashing so cuMemGetInfo sees full UMA headroom for the prompt cache.
  python3 -I - "$BF16_NGRAM_RAW_DIR" "$BF16_NGRAM_DIR" "$MODEL_DIR" <<'PY' 2>/dev/null || true
import glob, os, sys
for d in sys.argv[1:]:
    for p in glob.glob(os.path.join(d, "*.safetensors")):
        if os.path.isfile(p) and not os.path.islink(p):
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
PY
fi
log "tensorfold-native serve $MODEL_MOUNT --name $SERVED_NAME --host $CONTAINER_HOST --port $CONTAINER_PORT ${SERVE_ARGS[*]}${USER_ARGS[*]+ ${USER_ARGS[*]}}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus all --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ${KEY_ARGS[@]+"${KEY_ARGS[@]}"}
          "${MODEL_MOUNTS[@]}"
          ${DRAFT_MOUNT[@]+"${DRAFT_MOUNT[@]}"}
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          tensorfold-native serve "$MODEL_MOUNT" --name "$SERVED_NAME" --host "$CONTAINER_HOST" --port "$CONTAINER_PORT"
          "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  if [[ "$PROXY" == 1 ]]; then
    printf '[dry-run proxy]\n  UPSTREAM=%s BIND=%s PORT=%s CONTEXT_WINDOW=%s DEFAULT_CONSENSUS=%s TOOL_CONSENSUS_N=%s TOOL_CONSENSUS_RTOK=%s TOOL_QUORUM_CANCEL=%s LOOP_GUARD=%s CONTEXT_COMPACT=%s CONSENSUS_PY_TOOL=%s python3 -u proxy/qwen4_consensus_proxy.py\n' \
      "$ENGINE_URL" "$EFF_HOST" "$EFF_PORT" "$EFF_CTX" "$DEFAULT_CONSENSUS" "$TOOL_CONSENSUS_N" "$TOOL_CONSENSUS_RTOK" "$TOOL_QUORUM_CANCEL" "$PROXY_LOOP_GUARD" "$CONTEXT_COMPACT" "$CONSENSUS_PY_TOOL"
  fi
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 && "$PROXY" != 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~$WEIGHTS_GIB GiB of weights and the $(drafts_label) drafter"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
loaded_gib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%.1f", s / 1024 }'
}
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until curl -sf --max-time 5 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "$ENGINE_URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    printf '  %s⋯ %ss elapsed, %s GiB on the GPU (%s GiB free)%s\n' "$D" "$((SECONDS - start))" "$(loaded_gib)" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Engine answered after ${LOADED_S}s"

if [[ "$PROXY" == 1 ]]; then
  mkdir -p "$LOG_DIR" "$STATE_DIR"
  log "Starting qwen4_consensus_proxy on ${EFF_HOST}:${EFF_PORT} -> ${ENGINE_URL} (logs: $PROXY_LOG_FILE)"
  (
    export UPSTREAM="$ENGINE_URL"
    export BIND="$EFF_HOST"
    export PORT="$EFF_PORT"
    export CONTEXT_WINDOW="$EFF_CTX"
    export DEFAULT_CONSENSUS TOOL_CONSENSUS_N TOOL_CONSENSUS_RTOK TOOL_QUORUM_CANCEL
    export LOOP_GUARD="$PROXY_LOOP_GUARD"
    export CONTEXT_COMPACT CONSENSUS_PY_TOOL
    [[ -z "${TENSORFOLD_API_KEY:-}" ]] || export TENSORFOLD_API_KEY
    nohup python3 -u ./proxy/qwen4_consensus_proxy.py > "$PROXY_LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PROXY_PID_FILE"
  )
  proxy_ready=0
  for _ in $(seq 1 30); do
    if curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; then
      proxy_ready=1
      break
    fi
    _ppid=$(cat "$PROXY_PID_FILE" 2>/dev/null || true)
    if [[ ! "$_ppid" =~ ^[0-9]+$ ]] || ! kill -0 "$_ppid" 2>/dev/null; then
      tail -n 40 "$PROXY_LOG_FILE" 2>/dev/null | sed 's/^/  │ /' >&2 || true
      die "qwen4_consensus_proxy exited before becoming ready (see $PROXY_LOG_FILE)"
    fi
    sleep 1
  done
  (( proxy_ready == 1 )) || { tail -n 40 "$PROXY_LOG_FILE" 2>/dev/null | sed 's/^/  │ /' >&2 || true; die "qwen4_consensus_proxy did not answer /health on $URL"; }
  log "Proxy ready on ${EFF_HOST}:${EFF_PORT} (PID $(cat "$PROXY_PID_FILE"))"
  if [[ "${FOREGROUND:-0}" == 1 ]]; then
    trap './stop.sh; exit 130' INT TERM
    tail -n +1 -f "$PROXY_LOG_FILE" &
    docker logs -f "$CONTAINER_NAME" || true
    ./stop.sh
    exit 0
  fi
fi

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$EFF_NAME")
body=$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": "Reply with OK."}]}))' "$SERVED")
if smoke=$(curl -s --max-time 180 ${AUTH_CURL[@]+"${AUTH_CURL[@]}"} "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); m = r["choices"][0]["message"]; c = (m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print(repr(c[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$EFF_HOST" == 0.0.0.0 || "$EFF_HOST" == "::" ]] || IP="$EFF_HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED" "$EFF_PORT" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$EFF_PORT/v1   (model: $SERVED)
    Loaded   in ${LOADED_S}s · ${avail_gb} GiB was free
    Model    $SERVE_MODEL_HOST_DIR ($QUANT_LABEL)
    Window   $EFF_CTX tokens · $EFF_PAR at once · $EFF_KV KV · ${EFF_CACHE:-auto} GiB cache · drafts $( [[ "$EFF_D2" == 1 ]] && echo DFlash2 || echo off ) · proxy $( [[ "$PROXY" == 1 ]] && echo "on (:$ENGINE_PORT -> :$EFF_PORT, logs: $PROXY_LOG_FILE)" || echo off )
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
