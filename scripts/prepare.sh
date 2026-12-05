#!/usr/bin/env bash
# Prepare this Spark to serve Qwen4-35B-A3B-FP8 with TensorFold's Zig engine (tensorfold-native, one GPU):
#   1. preflight: docker, the GPU, memory, disk
#   2. the image: tensorfold-native built from TensorFold (TF_REPO at TF_REF) plus patches/*.patch with Zig, on
#      NVIDIA's PyTorch container (kernels are embedded in the binary for sm_121), with libtfgrammar.so built from
#      the same patched tree over xgrammar v0.2.8 (commit pinned), and JPEG/WebP decoders (libjpeg-turbo 3.1.4.1,
#      libwebp 1.6.0).
#   3. the target checkpoint in MODEL_DIR (Qwen/Qwen4-35B-A3B-FP8 @ pinned revision) and DFlash2 drafter in DRAFTER_DIR
#      (RadixArk/Qwen4-35B-A3B-Dflash2 @ pinned revision), fetched by scripts/fetch.sh when incomplete. Validates
#      config.json, model.safetensors.index.json, tokenizer-compat/*, dflash_config, and verifies SHA-256 of all 33
#      shards, tiktoken.model, tokenizer-compat/tokenizer.json, and DFlash2 model.safetensors. The stamp is kept in
#      STATE_DIR by size and mtime, so later runs skip re-hashing unchanged files.
# ./start.sh runs this by itself when needed. Safe to re-run: every step skips work that is already done.
# Pass --rebuild to rebuild the image from scratch, --rehash to hash the weights again.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
REHASH=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --rehash) REHASH=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks"
_mem_here=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if (( _mem_here < MEM_FLOOR_GIB )); then
  _msg="only ${_mem_here} GiB MemAvailable (the floor is MEM_FLOOR_GIB=$MEM_FLOOR_GIB): stop other work first"
  if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$_msg"; else die "$_msg (MEM_CHECK=0 continues anyway)"; fi
fi
log "Memory: ${_mem_here} GiB MemAvailable (floor $MEM_FLOOR_GIB)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then warn "nvidia-smi not found"
elif ! nvidia-smi -L >/dev/null 2>&1; then warn "nvidia-smi failed: is the NVIDIA driver working?"; fi
docker info 2>/dev/null | grep -qi nvidia || warn "docker does not list an nvidia runtime; --gpus all may fail"

PATCHES_HASH=$(image_hash)
EXPECTED_PATCHES=11
shopt -s nullglob
_patch_files=(patches/*.patch)
shopt -u nullglob
PATCH_COUNT=${#_patch_files[@]}
(( PATCH_COUNT == EXPECTED_PATCHES )) || die "expected exactly ${EXPECTED_PATCHES} patches/*.patch, found ${PATCH_COUNT}: this recipe requires its complete engine patch series"
built_hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
free_gb() {
  local target=$1 out
  while [[ ! -e "$target" && "$target" != / ]]; do target=$(dirname "$target"); done
  out=$(df -BG --output=avail "$target" 2>/dev/null | tail -1 | tr -dc '0-9') || return 1
  [[ -n "$out" ]] || return 1
  echo "$out"
}
DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
need_img=0; [[ $REBUILD -eq 0 && "$built_hash" == "$PATCHES_HASH" ]] || need_img=$IMAGE_FREE_GB
have=$(free_gb "$DOCKER_ROOT") || die "cannot determine free disk space under Docker's root ($DOCKER_ROOT)"
(( have >= need_img )) || die "only ${have} GB free under Docker's root ($DOCKER_ROOT); the image needs ~${need_img} GB"
log "Disk: ${have} GB free under Docker's root"

if [[ $REBUILD -eq 1 || "$built_hash" != "$PATCHES_HASH" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 && [[ $REBUILD -eq 0 ]] || { log "Pulling base image $BASE_IMAGE"; docker pull "$BASE_IMAGE"; }
  log "Building $IMAGE (TensorFold ${TF_REF:0:12} from $TF_REPO, Zig $ZIG_VERSION, patches $PATCHES_HASH)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  mkdir -p "$ctx/patches"
  compgen -G 'patches/*.patch' >/dev/null && cp -- patches/*.patch "$ctx/patches/"
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  # shellcheck disable=SC2086  # DOCKER_BUILD_ARGS is a list of flags on purpose
  docker build ${DOCKER_BUILD_ARGS:-} ${nocache[@]+"${nocache[@]}"} -t "$IMAGE" --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg LIBJPEG_TURBO_VERSION="$LIBJPEG_TURBO_VERSION" --build-arg LIBJPEG_TURBO_SHA256="$LIBJPEG_TURBO_SHA256" \
    --build-arg LIBWEBP_VERSION="$LIBWEBP_VERSION" --build-arg LIBWEBP_SHA256="$LIBWEBP_SHA256" \
    --build-arg XGRAMMAR_REPO="$XGRAMMAR_REPO" --build-arg XGRAMMAR_TAG="$XGRAMMAR_TAG" --build-arg XGRAMMAR_REF="$XGRAMMAR_REF" \
    --build-arg NATIVE_FP_DECODE="$NATIVE_FP_DECODE" --build-arg PATCHES_HASH="$PATCHES_HASH" \
    --build-arg EXPECTED_PATCHES="$EXPECTED_PATCHES" \
    -f - "$ctx" <<'DOCKERFILE'
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS codecs
ARG LIBJPEG_TURBO_VERSION
ARG LIBJPEG_TURBO_SHA256
ARG LIBWEBP_VERSION
ARG LIBWEBP_SHA256
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake make && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /opt/codecs/lib /opt/codecs/doc && \
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz" && \
    echo "${LIBJPEG_TURBO_SHA256}  /tmp/libjpeg-turbo.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp && \
    cmake -S "/tmp/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)" && \
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* /opt/codecs/lib/ && \
    cp "/tmp/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}/LICENSE.md" /opt/codecs/doc/libjpeg-turbo-LICENSE.md && \
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz" && \
    echo "${LIBWEBP_SHA256}  /tmp/libwebp.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/libwebp.tar.gz -C /tmp && \
    cmake -S "/tmp/libwebp-${LIBWEBP_VERSION}" -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF && \
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)" && \
    cp -a /tmp/build-webp/libwebpdecoder.so.3* /opt/codecs/lib/ && \
    cp "/tmp/libwebp-${LIBWEBP_VERSION}/COPYING" /opt/codecs/doc/libwebp-BSD-3-Clause.txt && \
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg /tmp/libwebp* /tmp/build-webp

FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
ARG EXPECTED_PATCHES=11
COPY patches /opt/tf-patches
RUN cd /tensorfold && applied=0 && \
    for p in $(LC_ALL=C ls /opt/tf-patches/*.patch); do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; applied=$((applied + 1)); done && \
    test "$applied" -eq "${EXPECTED_PATCHES}"
# fatbins + native only: kernels are embedded in tensorfold-native for sm_121
ARG NATIVE_FP_DECODE=1
RUN cd /tensorfold && NFP=false && if [ "${NATIVE_FP_DECODE}" = 1 ]; then NFP=true; fi && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dsm=121 -Dnative-fp-decode="$NFP" --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins native && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
# libtfgrammar.so (structured output, required tool calls) from the patched tree over xgrammar v0.2.8 at its pinned commit
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /tensorfold && /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast --prefix /opt/tensorfold -j"$(nproc)" && \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/dlpack-Apache-2.0.txt
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done

FROM ${BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
COPY --from=codecs /opt/codecs/doc/ /opt/tensorfold/share/doc/tensorfold/LICENSES-codecs/
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
ARG PATCHES_HASH
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded
ENV CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
DOCKERFILE
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with patches $PATCHES_HASH"
fi
docker run --rm --network none --entrypoint /bin/sh "$IMAGE" -c \
  'test -x /opt/tensorfold/native/bin/tensorfold-native && test -s /opt/tensorfold/native/lib/libtfgrammar.so && /opt/tensorfold/native/bin/tensorfold-native serve --help >/dev/null' ||
  die "$IMAGE failed binary/grammar smoke check (rebuild with scripts/prepare.sh --rebuild)"
log "Image $IMAGE: tensorfold-native, libtfgrammar.so, kernel set present"

target_complete() {
  [[ -s "$MODEL_DIR/config.json" && -s "$MODEL_DIR/generation_config.json" && \
     -s "$MODEL_DIR/model.safetensors.index.json" && -s "$MODEL_DIR/tokenizer_config.json" && \
     -s "$MODEL_DIR/tiktoken.model" && -s "$MODEL_DIR/tokenizer-compat/tokenizer.json" && \
     -s "$MODEL_DIR/tokenizer-compat/tokenizer_config.json" && \
     -s "$MODEL_DIR/tokenizer-compat/chat_template.jinja" ]] || return 1
  local i
  for i in $(seq -w 1 33); do
    [[ -s "$MODEL_DIR/model-000${i}-of-00033.safetensors" && ! -e "$MODEL_DIR/model-000${i}-of-00033.safetensors.part" ]] || return 1
  done
  return 0
}

dir_gib() {
  local d=$1 b
  [[ -d "$d" ]] || { echo 0; return 0; }
  b=$(du -sB1 "$d" 2>/dev/null | awk '{print $1}') || b=0
  echo $(( b / 1073741824 ))
}
if [[ "${MODEL_FETCH:-0}" == 1 ]] && ! target_complete; then
  mkdir -p "$MODEL_DIR"
  have_dir_gib=$(dir_gib "$MODEL_DIR")
  need_fetch_gib=$(( CKPT_GIB - have_dir_gib )); (( need_fetch_gib < 2 )) && need_fetch_gib=2
  m_free=$(free_gb "$MODEL_DIR") || die "cannot determine free disk space under MODEL_DIR ($MODEL_DIR)"
  (( m_free >= need_fetch_gib )) || die "only ${m_free} GiB free under MODEL_DIR ($MODEL_DIR); fetching remaining files needs ~${need_fetch_gib} GiB"
  log "$MODEL_LABEL is not complete in $MODEL_DIR: fetching it (~56.1 GiB / 60.2 GB total, resumable)"
  ./scripts/fetch.sh "$MODEL_DIR"
fi
if [[ "$DFLASH2" == 1 && "${DRAFTER_FETCH:-0}" == 1 ]] && ! [[ -s "$DRAFTER_DIR/$DRAFTER_NAME" && -s "$DRAFTER_DIR/config.json" && ! -e "$DRAFTER_DIR/$DRAFTER_NAME.part" ]]; then
  mkdir -p "$DRAFTER_DIR"
  d_free=$(free_gb "$DRAFTER_DIR") || die "cannot determine free disk space under DRAFTER_DIR ($DRAFTER_DIR)"
  (( d_free >= 2 )) || die "only ${d_free} GiB free under DRAFTER_DIR ($DRAFTER_DIR); fetching DFlash2 requires ~2 GiB"
  log "The DFlash2 draft model is not complete in $DRAFTER_DIR: fetching it (~0.74 GiB, resumable)"
  ./scripts/fetch.sh drafter "$DRAFTER_DIR"
fi
log "Verifying the checkpoint at $MODEL_DIR ($MODEL_LABEL)"
[[ -d "$MODEL_DIR" ]] || die "MODEL_DIR=$MODEL_DIR is not a directory: point it at the $MODEL_LABEL folder"
if ! shadow_err=$(check_no_shadows); then die "the checkpoint at $MODEL_DIR is not ready: $shadow_err"; fi
# Verify and repair pinned metadata files BEFORE parsing JSON so a corrupt/malformed nonempty file can self-heal.
if ! (cd "$MODEL_DIR" && printf '%s\n' "$TARGET_META_SHA256_MANIFEST" | sha256sum -c --quiet -); then
  if [[ "${MODEL_FETCH:-0}" == 1 ]]; then
    warn "target metadata SHA-256 mismatch in $MODEL_DIR; repairing via scripts/fetch.sh"
    ./scripts/fetch.sh "$MODEL_DIR"
    (cd "$MODEL_DIR" && printf '%s\n' "$TARGET_META_SHA256_MANIFEST" | sha256sum -c --quiet -) ||
      die "target metadata SHA-256 verification failed in $MODEL_DIR after repair"
  else
    die "target metadata SHA-256 verification failed in $MODEL_DIR"
  fi
fi
CHECK_PY='
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "qwen4_moe":
    sys.exit("model_type is %r, not qwen4_moe" % cfg.get("model_type"))
q = cfg.get("quantization_config") or {}
if str(q.get("quant_method", "")).lower() != "fp8":
    sys.exit("not an FP8 checkpoint (quant_method %r)" % q.get("quant_method"))
if q.get("weight_block_size") != [128, 128] or q.get("activation_scheme") != "dynamic":
    sys.exit("unexpected FP8 quantization_config: %r" % q)
t = cfg.get("text_config") or {}
if t.get("num_hidden_layers") != 40 or t.get("num_experts") != 256 or t.get("max_position_embeddings") != 1048576:
    sys.exit("unexpected text_config geometry: layers=%r experts=%r ctx=%r" % (
        t.get("num_hidden_layers"), t.get("num_experts"), t.get("max_position_embeddings")))
for shadow in ("tokenizer.json", "chat_template.jinja", "tokenizer"):
    if os.path.lexists(os.path.join(d, shadow)):
        sys.exit("unexpected %s would shadow verified tokenizer-compat/ files" % shadow)
for rel in ("tiktoken.model", "tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja"):
    p = os.path.join(d, rel)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        sys.exit("missing or empty tokenizer file: " + rel)
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
wm = idx.get("weight_map")
if not isinstance(wm, dict) or not wm:
    sys.exit("empty or invalid weight_map in model.safetensors.index.json")
shards = sorted(set(wm.values()))
expected_shards = [f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34)]
if shards != expected_shards:
    sys.exit("unexpected shard set in weight_map (got %d shards)" % len(shards))
bad = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
if bad:
    sys.exit("missing or empty shards: " + ", ".join(bad[:5]))
print("qwen4_moe, FP8 128x128 dynamic, %d layers, %d experts, ctx %d, %d tensors in %d shards" % (
    t["num_hidden_layers"], t["num_experts"], t["max_position_embeddings"], len(wm), len(shards)))'
info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" 2>&1) || die "the checkpoint at $MODEL_DIR is not ready: $info"
log "Checkpoint OK: $info"

if [[ "$DFLASH2" == 1 ]]; then
  [[ -s "$DRAFTER_DIR/$DRAFTER_NAME" && -s "$DRAFTER_DIR/config.json" ]] ||
    die "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_NAME): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTS=0"
  if ! (cd "$DRAFTER_DIR" && printf '%s\n' "$DRAFTER_META_SHA256_MANIFEST" | sha256sum -c --quiet -); then
    if [[ "${DRAFTER_FETCH:-0}" == 1 ]]; then
      warn "DFlash2 metadata SHA-256 mismatch in $DRAFTER_DIR; repairing via scripts/fetch.sh drafter"
      ./scripts/fetch.sh drafter "$DRAFTER_DIR"
      (cd "$DRAFTER_DIR" && printf '%s\n' "$DRAFTER_META_SHA256_MANIFEST" | sha256sum -c --quiet -) ||
        die "DFlash2 metadata SHA-256 verification failed in $DRAFTER_DIR after repair"
    else
      die "DFlash2 metadata SHA-256 verification failed in $DRAFTER_DIR"
    fi
  fi
  python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1])); d=c.get("dflash_config") or sys.exit("no dflash_config");
sys.exit(0 if d.get("target_layer_ids")==[19,23,27,31,35] and d.get("block_size")==8 else "not the Qwen4-35B-A3B DFlash2 draft")' "$DRAFTER_DIR/config.json" ||
    die "$DRAFTER_DIR/config.json is not RadixArk/Qwen4-35B-A3B-Dflash2"
  log "DFlash2 draft OK: $DRAFTER_DIR ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
fi

stamp=$(weights_stamp)
if [[ $REHASH -eq 0 && "$(cat "$VERIFIED_MARKER" 2>/dev/null)" == "$stamp" ]]; then
  log "SHA-256 already verified for all 33 shards, tokenizers, and DFlash2 (same referent identity/size/mtime; --rehash checks again)"
else
  log "Hashing all 33 target shards (~56 GiB) + tiktoken.model + tokenizer-compat/tokenizer.json; this takes a minute"
  if ! (cd "$MODEL_DIR" && printf '%s\n' "$TARGET_SHA256_MANIFEST" | sha256sum -c --quiet -); then
    if [[ "${MODEL_FETCH:-0}" == 1 ]]; then
      warn "target checkpoint SHA-256 mismatch in $MODEL_DIR; repairing corrupt/partial files via scripts/fetch.sh"
      ./scripts/fetch.sh "$MODEL_DIR"
      (cd "$MODEL_DIR" && printf '%s\n' "$TARGET_SHA256_MANIFEST" | sha256sum -c --quiet -) ||
        die "target checkpoint SHA-256 verification failed in $MODEL_DIR after repair"
    else
      die "target checkpoint SHA-256 verification failed in $MODEL_DIR"
    fi
  fi
  if [[ "$DFLASH2" == 1 ]]; then
    got=$(sha256sum "$DRAFTER_DIR/$DRAFTER_NAME" | cut -d' ' -f1)
    if [[ "$got" != "$DRAFTER_SHA256" ]]; then
      if [[ "${DRAFTER_FETCH:-0}" == 1 ]]; then
        warn "$DRAFTER_DIR/$DRAFTER_NAME SHA-256 mismatch ($got != $DRAFTER_SHA256); repairing via scripts/fetch.sh drafter"
        ./scripts/fetch.sh drafter "$DRAFTER_DIR"
        got=$(sha256sum "$DRAFTER_DIR/$DRAFTER_NAME" | cut -d' ' -f1)
      fi
      [[ "$got" == "$DRAFTER_SHA256" ]] || die "$DRAFTER_DIR/$DRAFTER_NAME SHA-256 is $got, not $DRAFTER_SHA256 ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
    fi
  fi
  stamp=$(weights_stamp)
  printf '%s' "$stamp" > "$VERIFIED_MARKER"
  log "SHA-256 OK: all 33 target shards, tokenizers$( [[ "$DFLASH2" == 1 ]] && echo ", and DFlash2 ${DRAFTER_SHA256:0:12}") verified"
fi
prepared_state > "$PREPARED_MARKER"
log "Done. Start the server with ./start.sh (port $PORT)."
