#!/usr/bin/env bash
# Bare-metal Qwen4-35B-A3B-FP8 (TensorFold patches 0001-0014) controller for Google Colab G4
# (1x NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, sm_120, x86_64).
#
# Defaults:
#   - 256K x 8 FP8 KV (~27.4 GiB KV) + 24 GiB GDN prompt cache + 37.64 GiB weights (~89 GiB in 96 GB VRAM)
#   - BF16_NGRAM=1 (zero-copy NVMe pread, ~95 GiB disk, 0 extra VRAM; set BF16_NGRAM=0 for ~57 GiB disk)
#   - DFlash2 nvfp4 drafter, Qwen4 sampling (temp=1.0, top_p=0.95, top_k=20), --thinking
#   - Reusable /opt/tensorfold tarball cached to Google Drive when mounted at /content/drive/MyDrive
#
# Usage:
#   bash colab/qwen4_colab_g4.sh setup        # build/restore sm_120 engine + fetch & SHA-256 verify weights
#   bash colab/qwen4_colab_g4.sh build        # build/restore sm_120 engine binary only
#   bash colab/qwen4_colab_g4.sh fetch        # fetch + SHA-256 verify weights (+ BF16 ngram overlay) only
#   bash colab/qwen4_colab_g4.sh start-stock  # launch tensorfold-native directly on 127.0.0.1:8888
#   bash colab/qwen4_colab_g4.sh start-ours   # launch engine on :8889 + qwen4_consensus_proxy on :8888
#   bash colab/qwen4_colab_g4.sh stop         # stop engine and proxy
#   bash colab/qwen4_colab_g4.sh status       # show GPU, PIDs, and /health capabilities
#   bash colab/qwen4_colab_g4.sh all          # setup + start-ours (or start-stock when PROXY=0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- Colab G4 defaults (override via env before sourcing scripts/config.sh) ---
WORK_ROOT="${WORK_ROOT:-/content/qwen4}"
MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/models/Qwen4-35B-A3B-FP8}"
BF16_NGRAM="${BF16_NGRAM:-1}"
BF16_NGRAM_RAW_DIR="${BF16_NGRAM_RAW_DIR:-$WORK_ROOT/models/qwen4-bf16-ngram-raw}"
BF16_NGRAM_DIR="${BF16_NGRAM_DIR:-$WORK_ROOT/models/Qwen4-35B-A3B-FP8-bf16ngram}"
DRAFTER_DIR="${DRAFTER_DIR:-$WORK_ROOT/models/Qwen4-35B-A3B-Dflash2}"
STATE_DIR="${STATE_DIR:-$WORK_ROOT/state}"
LOG_DIR="${LOG_DIR:-$WORK_ROOT/logs}"
KERNEL_CACHE="${KERNEL_CACHE:-$WORK_ROOT/cache}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8888}"
ENGINE_PORT="${ENGINE_PORT:-8889}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-8}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-24}"
KV_DTYPE="${KV_DTYPE:-fp8}"
TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-4}"

export MODEL_DIR BF16_NGRAM BF16_NGRAM_RAW_DIR BF16_NGRAM_DIR DRAFTER_DIR
export STATE_DIR LOG_DIR KERNEL_CACHE HOST PORT ENGINE_PORT CONTEXT PARALLEL PROMPT_CACHE_GIB KV_DTYPE TENSORFOLD_MEMORY_RESERVE_GIB

# Source pinned model revisions, SHA-256 manifests, TensorFold ref, and helpers from the repo
cd "$REPO_ROOT"
# shellcheck source=scripts/config.sh
source "$REPO_ROOT/scripts/config.sh"

# Override Zig SHA-256 for x86_64 Linux (scripts/config.sh pins aarch64 for DGX Spark)
ZIG_X86_SHA256="${ZIG_X86_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
SM="${SM:-120}"
ZIG_CPU="${ZIG_CPU:-x86_64_v3}"
INSTALL_CUDA_13_3="${INSTALL_CUDA_13_3:-1}"
PREFIX="${PREFIX:-/opt/tensorfold}"
PREBUILT_TAR="${PREBUILT_TAR:-$WORK_ROOT/tensorfold-qwen4-sm${SM}.tar.gz}"
DRIVE_CACHE_DIR="${DRIVE_CACHE_DIR:-/content/drive/MyDrive/qwen4-tensorfold-cache}"
ENGINE_PID_FILE="$STATE_DIR/engine.pid"
ENGINE_LOG_FILE="$LOG_DIR/engine.log"

if [[ -z "${TENSORFOLD_API_KEY:-}" && -f "$WORK_ROOT/secret.env" ]]; then
  # shellcheck disable=SC1091
  source "$WORK_ROOT/secret.env"
fi

detect_nvcc() {
  local candidate
  for candidate in /usr/local/cuda-13.3/bin/nvcc /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    [[ -n "$candidate" && -x "$candidate" ]] && { echo "$candidate"; return 0; }
  done
  return 1
}

nvcc_ver_num() {
  "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9]\+\)\.\([0-9]\+\).*/\1 \2/p' | awk '{printf "%d%02d", $1, $2}'
}

ensure_cuda_runtime_libs() {
  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    return 0
  fi
  if [[ "$INSTALL_CUDA_13_3" == 1 ]]; then
    local ubuntu_ver="ubuntu2204"
    if grep -q 'VERSION_ID="24.04"' /etc/os-release 2>/dev/null; then
      ubuntu_ver="ubuntu2404"
    fi
    if [[ ! -f "/etc/apt/sources.list.d/cuda-${ubuntu_ver}-x86_64.list" ]]; then
      curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${ubuntu_ver}/x86_64/cuda-keyring_1.1-1_all.deb"
      dpkg -i /tmp/cuda-keyring.deb >/dev/null
      rm -f /tmp/cuda-keyring.deb
      apt-get update -qq
    fi
    apt-get install -y -qq --no-install-recommends cuda-cudart-13-3 libcublas-13-3 >/dev/null || true
  fi
}

ensure_cuda_toolchain() {
  local nvcc_bin ver=0
  nvcc_bin=$(detect_nvcc || true)
  [[ -n "$nvcc_bin" ]] && ver=$(nvcc_ver_num "$nvcc_bin" || echo 0)
  log "Detected nvcc: ${nvcc_bin:-none} (version code: $ver)"

  if (( ver < 1302 )) && [[ "$INSTALL_CUDA_13_3" == 1 ]]; then
    log "Installing CUDA 13.3 nvcc + runtime libs for sm_${SM} / PTX ISA 9.2..."
    local ubuntu_ver="ubuntu2204"
    if grep -q 'VERSION_ID="24.04"' /etc/os-release 2>/dev/null; then
      ubuntu_ver="ubuntu2404"
    fi
    curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${ubuntu_ver}/x86_64/cuda-keyring_1.1-1_all.deb"
    dpkg -i /tmp/cuda-keyring.deb >/dev/null
    rm -f /tmp/cuda-keyring.deb
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends cuda-nvcc-13-3 cuda-cudart-dev-13-3 cuda-crt-13-3 cuda-cccl-13-3 libcublas-dev-13-3
    nvcc_bin=/usr/local/cuda-13.3/bin/nvcc
    ver=$(nvcc_ver_num "$nvcc_bin" || echo 0)
    log "Installed nvcc: $nvcc_bin (version code: $ver)"
  fi

  [[ -n "$nvcc_bin" && -x "$nvcc_bin" ]] || die "nvcc not found"
  if (( ver < 1302 )) && [[ "$NATIVE_FP_DECODE" == 1 ]]; then
    warn "nvcc < 13.2 detected (code $ver); setting NATIVE_FP_DECODE=0"
    NATIVE_FP_DECODE=0
  fi
  NVCC_BIN="$nvcc_bin"
}

check_gpu() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found — make sure Colab runtime is set to G4 (RTX PRO 6000)"
  local info
  info=$(nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv,noheader | head -1)
  log "GPU: $info"
  local free_gb
  free_gb=$(df -BG --output=avail "$WORK_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9' || df -BG --output=avail /content 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
  log "Disk free under $WORK_ROOT: ${free_gb} GB (BF16_NGRAM=$BF16_NGRAM needs ~$( [[ "$BF16_NGRAM" == 1 ]] && echo 100 || echo 60 ) GB)"
  if [[ "$BF16_NGRAM" == 1 ]] && (( free_gb > 0 && free_gb < 102 )); then
    warn "Tight disk (${free_gb} GB free) for BF16_NGRAM=1 (~95 GB); set BF16_NGRAM=0 if download runs out of space"
  fi
}

build_or_restore_engine() {
  mkdir -p "$WORK_ROOT" "$STATE_DIR" "$LOG_DIR" "$KERNEL_CACHE/nv"
  local patch_hash cache_tar=""
  patch_hash=$(LC_ALL=C cat "$REPO_ROOT"/patches/*.patch | sha256sum | cut -c1-12)
  if [[ -n "$DRIVE_CACHE_DIR" && -d "$(dirname "$DRIVE_CACHE_DIR")" ]]; then
    mkdir -p "$DRIVE_CACHE_DIR"
    cache_tar="$DRIVE_CACHE_DIR/tensorfold-qwen4-sm${SM}-nfp${NATIVE_FP_DECODE}-${patch_hash}.tar.gz"
  fi

  if [[ -x "$PREFIX/native/bin/tensorfold-native" && -s "$PREFIX/native/lib/libtfgrammar.so" ]]; then
    if [[ "$(cat "$STATE_DIR/engine.patch_hash" 2>/dev/null || true)" == "$patch_hash" ]]; then
      log "TensorFold already installed at $PREFIX (patches $patch_hash)"
      return 0
    fi
  fi

  local restore_from=""
  if [[ -s "$PREBUILT_TAR" ]]; then
    restore_from="$PREBUILT_TAR"
  elif [[ -n "$cache_tar" && -s "$cache_tar" ]]; then
    restore_from="$cache_tar"
  fi

  if [[ -n "$restore_from" ]]; then
    log "Restoring prebuilt TensorFold sm_${SM} binary from $restore_from"
    ensure_cuda_runtime_libs
    mkdir -p "$PREFIX"
    tar -xzf "$restore_from" -C /
    ln -sf "$PREFIX/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native
    printf '%s\n' "$patch_hash" > "$STATE_DIR/engine.patch_hash"
    if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
      export LD_LIBRARY_PATH="/usr/local/cuda-13.3/lib64:${LD_LIBRARY_PATH:-}"
    fi
    log "Restored: $(tensorfold-native --version)"
    return 0
  fi

  log "Installing bare-metal build dependencies..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ca-certificates curl git xz-utils cmake make nasm

  ensure_cuda_toolchain

  # 1. Zig 0.17.0 (x86_64, SHA-256 verified)
  if [[ ! -x /opt/zig/zig ]]; then
    log "Downloading Zig $ZIG_VERSION (x86_64)..."
    curl -fsSL --retry 3 -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz"
    echo "${ZIG_X86_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -
    mkdir -p /opt/zig
    tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1
    rm -f /tmp/zig.tar.xz
  fi
  log "Zig: $(/opt/zig/zig version)"

  # 2. Vision codecs (libjpeg-turbo + libwebp, SHA-256 verified from scripts/config.sh)
  mkdir -p "$PREFIX/native/lib"
  if [[ ! -e "$PREFIX/native/lib/libturbojpeg.so.0" ]]; then
    log "Building libjpeg-turbo $LIBJPEG_TURBO_VERSION..."
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz"
    echo "${LIBJPEG_TURBO_SHA256}  /tmp/libjpeg-turbo.tar.gz" | sha256sum -c -
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp
    cmake -S "/tmp/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)"
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* "$PREFIX/native/lib/"
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg
  fi
  if [[ ! -e "$PREFIX/native/lib/libwebpdecoder.so.3" ]]; then
    log "Building libwebp $LIBWEBP_VERSION..."
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz"
    echo "${LIBWEBP_SHA256}  /tmp/libwebp.tar.gz" | sha256sum -c -
    tar -xzf /tmp/libwebp.tar.gz -C /tmp
    cmake -S "/tmp/libwebp-${LIBWEBP_VERSION}" -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
      -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)"
    cp -a /tmp/build-webp/libwebpdecoder.so.3* "$PREFIX/native/lib/"
    rm -rf /tmp/libwebp* /tmp/build-webp
  fi

  # 3. Clone TensorFold at pinned commit & apply patches/0001..0014
  rm -rf /tmp/tensorfold
  log "Fetching TensorFold@${TF_REF:0:12} and applying patches/0001..0014..."
  git init -q /tmp/tensorfold
  git -C /tmp/tensorfold remote add origin "$TF_REPO"
  git -C /tmp/tensorfold fetch -q --depth 1 origin "$TF_REF"
  git -C /tmp/tensorfold checkout -q --detach FETCH_HEAD
  test "$(git -C /tmp/tensorfold rev-parse HEAD)" = "$TF_REF"
  local applied=0 p
  for p in "$REPO_ROOT"/patches/*.patch; do
    [[ -e "$p" ]] || continue
    log "  applying $(basename "$p")"
    git -C /tmp/tensorfold apply --check "$p"
    git -C /tmp/tensorfold apply "$p"
    applied=$((applied + 1))
  done
  (( applied == 14 )) || die "expected 14 patches, applied $applied"

  # 4. Build fatbins + native binary for sm_120
  local nfp_val=false
  [[ "$NATIVE_FP_DECODE" == 1 ]] && nfp_val=true
  log "Compiling TensorFold (sm_${SM}, cpu=${ZIG_CPU}, native-fp-decode=${nfp_val}) using $(nproc) cores..."
  (
    cd /tmp/tensorfold
    /opt/zig/zig build \
      -Dnvcc="$NVCC_BIN" \
      -Dsm="$SM" \
      -Dcpu="$ZIG_CPU" \
      -Dnative-fp-decode="$nfp_val" \
      -Doptimize=fast \
      --prefix "$PREFIX" \
      -j"$(nproc)" \
      fatbins native
  )
  test -x "$PREFIX/native/bin/tensorfold-native"

  # 5. Build libtfgrammar.so (xgrammar v0.2.8)
  rm -rf /tmp/xgrammar
  log "Building libtfgrammar.so (xgrammar $XGRAMMAR_TAG)..."
  git clone -q --depth 1 --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules "$XGRAMMAR_REPO" /tmp/xgrammar
  test "$(git -C /tmp/xgrammar rev-parse HEAD)" = "$XGRAMMAR_REF"
  (
    cd /tmp/tensorfold
    /opt/zig/zig build grammar -Dxgrammar=/tmp/xgrammar -Doptimize=ReleaseFast --prefix "$PREFIX" -j"$(nproc)"
  )
  test -s "$PREFIX/native/lib/libtfgrammar.so"

  rm -rf /tmp/tensorfold /tmp/xgrammar
  ln -sf "$PREFIX/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native
  printf '%s\n' "$patch_hash" > "$STATE_DIR/engine.patch_hash"
  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.3/lib64:${LD_LIBRARY_PATH:-}"
  fi
  log "Built successfully: $(tensorfold-native --version)"

  tar -czf "$PREBUILT_TAR" "$PREFIX"
  log "Saved reusable binary archive: $PREBUILT_TAR ($(du -h "$PREBUILT_TAR" | awk '{print $1}'))"
  if [[ -n "$cache_tar" ]]; then
    cp -f "$PREBUILT_TAR" "$cache_tar"
    log "Cached binary archive to Google Drive: $cache_tar"
  fi
}

build_bf16_overlay() {
  python3 -I - "$MODEL_DIR" "$BF16_NGRAM_RAW_DIR" "$BF16_NGRAM_DIR" "$BF16_NGRAM_EXTRACTED11_NAME" <<'PY'
import json, pathlib, struct, sys

fp8_dir = pathlib.Path(sys.argv[1]).resolve()
raw_dir = pathlib.Path(sys.argv[2]).resolve()
out_dir = pathlib.Path(sys.argv[3]).resolve()
ext11_name = sys.argv[4]
out_dir.mkdir(parents=True, exist_ok=True)

bf16_pure = {f"model-{i:05d}-of-00033.safetensors" for i in range(1, 11)}
for p in sorted(fp8_dir.iterdir()):
    if p.name in ("model.safetensors.index.json", "config.json") or p.name in bf16_pure:
        continue
    tgt = out_dir / p.name
    if tgt.is_symlink() and tgt.resolve() == p:
        continue
    if tgt.is_symlink():
        tgt.unlink()
    elif tgt.exists():
        if p.name == "model-00011-of-00033.safetensors":
            continue
        tgt.unlink()
    tgt.symlink_to(p)

for fn in sorted(bf16_pure):
    src = raw_dir / fn
    tgt = out_dir / fn
    if tgt.is_symlink() and tgt.resolve() == src:
        continue
    if tgt.exists() or tgt.is_symlink():
        tgt.unlink()
    tgt.symlink_to(src)

idx = json.loads((fp8_dir / "model.safetensors.index.json").read_text())
wm = idx["weight_map"]
wm.pop("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", None)
for i in range(120, 128):
    k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
    if k not in wm:
        sys.exit(f"missing expected key in FP8 index: {k}")
    wm[k] = ext11_name
(out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")

cfg = json.loads((fp8_dir / "config.json").read_text())
q = cfg.get("quantization_config") or {}
m = list(q.get("modules_to_not_convert") or [])
for entry in (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
    "model.layers.1.ple.ple_embedding.ngram_embedding",
):
    if entry not in m:
        m.append(entry)
q["modules_to_not_convert"] = m
cfg["quantization_config"] = q
(out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

for test_fn, test_k in (
    ("model-00001-of-00033.safetensors", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"),
    (ext11_name, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"),
):
    with open(out_dir / test_fn, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(hl))
        if h.get(test_k, {}).get("dtype") != "BF16":
            sys.exit(f"{test_fn}:{test_k} is not BF16")
print(f"overlay ready ({len(wm)} tensors, 128 BF16 ngram shards)")
PY
}

fetch_and_verify_weights() {
  mkdir -p "$MODEL_DIR" "$DRAFTER_DIR" "$STATE_DIR"
  log "Fetching & SHA-256 verifying Qwen4-35B-A3B-FP8 (~56.1 GiB)..."
  "$REPO_ROOT/scripts/fetch.sh" "$MODEL_DIR"

  if [[ "$DFLASH2" == 1 ]]; then
    log "Fetching & SHA-256 verifying DFlash2 drafter (~0.74 GiB)..."
    "$REPO_ROOT/scripts/fetch.sh" drafter "$DRAFTER_DIR"
  fi

  if [[ "$BF16_NGRAM" == 1 ]]; then
    mkdir -p "$BF16_NGRAM_RAW_DIR" "$BF16_NGRAM_DIR"
    log "Fetching & SHA-256 verifying BF16 ngram PLE shards (~38.4 GiB)..."
    "$REPO_ROOT/scripts/fetch.sh" bf16-ngram "$BF16_NGRAM_RAW_DIR" "$BF16_NGRAM_DIR"
    local ng_info
    ng_info=$(build_bf16_overlay)
    log "BF16 ngram overlay OK: $BF16_NGRAM_DIR ($ng_info)"
  fi
  log "All checkpoints ready and SHA-256 verified."
}

stop_all() {
  local pf pid
  for pf in "$PROXY_PID_FILE" "$ENGINE_PID_FILE"; do
    if [[ -f "$pf" ]]; then
      pid=$(cat "$pf" 2>/dev/null || true)
      if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
        log "Stopping PID $pid ($(basename "$pf"))..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
      fi
      rm -f "$pf"
    fi
  done
  pkill -f "qwen4_consensus_proxy.py" 2>/dev/null || true
  pkill -f "tensorfold-native serve" 2>/dev/null || true
  log "Stopped engine and proxy."
}

start_arm() {
  local arm=$1
  stop_all
  mkdir -p "$STATE_DIR" "$LOG_DIR" "$KERNEL_CACHE/nv"

  [[ -x "$PREFIX/native/bin/tensorfold-native" ]] || die "tensorfold-native missing at $PREFIX; run 'bash colab/qwen4_colab_g4.sh setup' first"
  local serve_dir="$MODEL_DIR"
  if [[ "$BF16_NGRAM" == 1 ]]; then
    [[ -f "$BF16_NGRAM_DIR/config.json" ]] || die "BF16 ngram overlay missing at $BF16_NGRAM_DIR; run setup or set BF16_NGRAM=0"
    serve_dir="$BF16_NGRAM_DIR"
    # Advise OS to drop page-cached shards before launch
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

  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.3/lib64:${LD_LIBRARY_PATH:-}"
  fi
  export CUDA_CACHE_PATH="$KERNEL_CACHE/nv"
  export TENSORFOLD_MEMORY_RESERVE_GIB TENSORFOLD_NO_UPDATE_CHECK
  export TF_FLASHNEXT_PLE_IO TF_FLASHNEXT_WARM_AHEAD
  [[ -z "${TF_FLASHNEXT_DRAFT_CUTS:-}" ]] || export TF_FLASHNEXT_DRAFT_CUTS
  [[ -z "${TENSORFOLD_API_KEY:-}" ]] || export TENSORFOLD_API_KEY

  local eng_port="$PORT"
  [[ "$arm" == ours ]] && eng_port="$ENGINE_PORT"

  local args=(
    serve "$serve_dir"
    --name "$SERVED_NAME"
    --host 127.0.0.1
    --port "$eng_port"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --kv-cache "$KV_DTYPE"
    --prompt-cache-gib "$PROMPT_CACHE_GIB"
  )
  [[ "$THINKING" == 1 ]] && args+=(--thinking) || args+=(--no-thinking)
  [[ -z "$REASONING_EFFORT" ]] || args+=(--reasoning-effort "$REASONING_EFFORT")
  [[ -z "$THINKING_BUDGET" ]] || args+=(--thinking-budget "$THINKING_BUDGET")
  [[ -z "$THINKING_RESERVE" ]] || args+=(--thinking-reserve "$THINKING_RESERVE")
  [[ "$LOOP_GUARD" == 1 ]] && args+=(--loop-guard)
  [[ "$TOOL_THINK_CLOSE" == 1 ]] && args+=(--tool-think-close)
  if [[ "$DRAFTS" != 1 ]]; then
    args+=(--no-drafts)
  else
    args+=(--drafter "$DRAFTER_DIR")
  fi
  if [[ "$VISION" == 1 ]]; then
    args+=(--vision)
    [[ "$VISION_URLS" == 1 ]] && args+=(--vision-urls)
    [[ -z "$VISION_MAX_IMAGES" ]] || args+=(--vision-max-images "$VISION_MAX_IMAGES")
    [[ -z "$VISION_IMAGE_TOKENS" ]] || args+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
  fi

  log "Launching arm=$arm: tensorfold-native ${args[*]}"
  nohup "$PREFIX/native/bin/tensorfold-native" "${args[@]}" > "$ENGINE_LOG_FILE" 2>&1 < /dev/null &
  echo $! > "$ENGINE_PID_FILE"

  local auth_hdr=()
  [[ -n "${TENSORFOLD_API_KEY:-}" ]] && auth_hdr=(-H "Authorization: Bearer ${TENSORFOLD_API_KEY}")
  local eng_url="http://127.0.0.1:${eng_port}"
  local t0=$SECONDS
  log "Waiting for engine at ${eng_url}/health ..."
  until curl -sf --max-time 5 ${auth_hdr[@]+"${auth_hdr[@]}"} "${eng_url}/health" >/dev/null 2>&1; do
    if ! kill -0 "$(cat "$ENGINE_PID_FILE")" 2>/dev/null; then
      tail -n 60 "$ENGINE_LOG_FILE"
      die "tensorfold-native exited unexpectedly"
    fi
    (( SECONDS - t0 < 600 )) || { tail -n 60 "$ENGINE_LOG_FILE"; die "timed out waiting for engine"; }
    sleep 3
  done
  log "Engine ready in $((SECONDS - t0))s on ${eng_url}"

  local api_url="http://127.0.0.1:${PORT}"
  if [[ "$arm" == ours ]]; then
    log "Launching qwen4_consensus_proxy on ${HOST}:${PORT} -> ${eng_url} (logs: $PROXY_LOG_FILE)"
    local proxy_env=(
      "UPSTREAM=$eng_url"
      "BIND=$HOST"
      "PORT=$PORT"
      "CONTEXT_WINDOW=$CONTEXT"
      "DEFAULT_CONSENSUS=$DEFAULT_CONSENSUS"
      "TOOL_CONSENSUS_N=$TOOL_CONSENSUS_N"
      "TOOL_CONSENSUS_RTOK=$TOOL_CONSENSUS_RTOK"
      "TOOL_QUORUM_CANCEL=$TOOL_QUORUM_CANCEL"
      "LOOP_GUARD=$PROXY_LOOP_GUARD"
      "CONTEXT_COMPACT=$CONTEXT_COMPACT"
      "CONSENSUS_PY_TOOL=$CONSENSUS_PY_TOOL"
    )
    [[ -z "${TENSORFOLD_API_KEY:-}" ]] || proxy_env+=("TENSORFOLD_API_KEY=$TENSORFOLD_API_KEY")
    nohup env "${proxy_env[@]}" python3 -u "$REPO_ROOT/proxy/qwen4_consensus_proxy.py" > "$PROXY_LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PROXY_PID_FILE"
    local ready=0 _i
    for _i in $(seq 1 30); do
      if curl -sf --max-time 5 "${api_url}/health" >/dev/null 2>&1; then
        ready=1
        break
      fi
      if ! kill -0 "$(cat "$PROXY_PID_FILE")" 2>/dev/null; then
        tail -n 40 "$PROXY_LOG_FILE"
        die "qwen4_consensus_proxy exited unexpectedly"
      fi
      sleep 1
    done
    (( ready == 1 )) || { tail -n 40 "$PROXY_LOG_FILE"; die "proxy did not answer /health"; }
    log "Proxy /health: $(curl -sf "${api_url}/health")"
  fi

  log "Running smoke test against ${api_url}/v1/chat/completions..."
  curl -sf --max-time 180 ${auth_hdr[@]+"${auth_hdr[@]}"} "${api_url}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${SERVED_NAME}\",\"max_tokens\":128,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}]}" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); m=r["choices"][0]["message"]; c=(m.get("content") or m.get("reasoning_content") or "").strip(); assert c; print("Smoke OK:", repr(c[:60]), "tokens:", r.get("usage",{}).get("completion_tokens"))'
  log "Arm '${arm}' is LIVE at ${api_url}/v1 (model: ${SERVED_NAME}, ${PARALLEL}x${CONTEXT}, ${KV_DTYPE} KV, ${PROMPT_CACHE_GIB} GiB cache, BF16_NGRAM=${BF16_NGRAM})"
}

show_status() {
  check_gpu
  for pf in "$ENGINE_PID_FILE" "$PROXY_PID_FILE"; do
    if [[ -f "$pf" ]] && kill -0 "$(cat "$pf")" 2>/dev/null; then
      log "$(basename "$pf"): running (PID $(cat "$pf"))"
    else
      log "$(basename "$pf"): stopped"
    fi
  done
  if curl -sf --max-time 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null; then
    echo
  else
    log "http://127.0.0.1:${PORT}/health unreachable"
  fi
}

case "${1:-all}" in
  setup)       check_gpu; build_or_restore_engine; fetch_and_verify_weights ;;
  build)       check_gpu; build_or_restore_engine ;;
  fetch)       check_gpu; fetch_and_verify_weights ;;
  start-stock) check_gpu; start_arm stock ;;
  start-ours)  check_gpu; start_arm ours ;;
  start)       check_gpu; if [[ "${PROXY:-1}" == 1 ]]; then start_arm ours; else start_arm stock; fi ;;
  stop)        stop_all ;;
  status)      show_status ;;
  all)         check_gpu; build_or_restore_engine; fetch_and_verify_weights; if [[ "${PROXY:-1}" == 1 ]]; then start_arm ours; else start_arm stock; fi ;;
  *)           die "Usage: $0 {setup|build|fetch|start-stock|start-ours|start|stop|status|all}" ;;
esac
