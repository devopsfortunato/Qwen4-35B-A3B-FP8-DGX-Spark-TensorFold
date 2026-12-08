# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
# Settings marked PROVISIONAL follow the engine build in patches/ and change when measured on Spark.
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Target checkpoint, mounted read-only at /models/qwen4. Pinned to Qwen/Qwen4-35B-A3B-FP8 at a specific revision and
# fetched into MODEL_DIR by scripts/fetch.sh when incomplete.
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Qwen4-35B-A3B-FP8}"
MODEL_LABEL="${MODEL_LABEL:-Qwen4-35B-A3B-FP8}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen4-35B-A3B-FP8}"
MODEL_REV="${MODEL_REV:-4d35041fcd017a5608bd83bb65388757919d029c}"
MODEL_FETCH="${MODEL_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh when the folder is incomplete
MODEL_MOUNT=/models/qwen4
# BF16_NGRAM=1 (default): stream unquantized BF16 ngram_embedding PLE shards (128 shards from Qwen/Qwen4-35B-A3B,
# ~38.4 GiB on NVMe via zero-copy pread) alongside FP8 MoE experts for higher quality and -18% fewer tokens with
# zero extra GPU VRAM. Set BF16_NGRAM=0 to use the checkpoint's bundled FP8 PLE (~56 GiB total disk).
BF16_NGRAM="${BF16_NGRAM:-1}"
BF16_NGRAM_REPO="${BF16_NGRAM_REPO:-Qwen/Qwen4-35B-A3B}"
BF16_NGRAM_REV="${BF16_NGRAM_REV:-849378c8db0d4537b7c6731738147378729d8920}"
BF16_NGRAM_RAW_DIR="${BF16_NGRAM_RAW_DIR:-$HOME/models/hf/qwen4-bf16-ngram-raw}"
BF16_NGRAM_DIR="${BF16_NGRAM_DIR:-$HOME/models/hf/Qwen4-35B-A3B-FP8-bf16ngram}"
BF16_NGRAM_FETCH="${BF16_NGRAM_FETCH:-1}"
BF16_NGRAM_GIB=42
if [[ "$BF16_NGRAM" == 1 ]]; then
  QUANT_LABEL="FP8 128x128 block-scaled experts, BF16 dense, BF16 PLE"
else
  QUANT_LABEL="FP8 128x128 block-scaled experts, BF16 dense, FP8 PLE"
fi
CKPT_GIB=57

# Pinned SHA-256 hashes for Qwen/Qwen4-35B-A3B @ 849378c8db0d4537b7c6731738147378729d8920 BF16 ngram shards (00001..00010 + extracted 11).
BF16_NGRAM_SHA256_MANIFEST='8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980  model-00001-of-00033.safetensors
d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb  model-00002-of-00033.safetensors
cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71  model-00003-of-00033.safetensors
04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be  model-00004-of-00033.safetensors
41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044  model-00005-of-00033.safetensors
d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce  model-00006-of-00033.safetensors
0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751  model-00007-of-00033.safetensors
c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779  model-00008-of-00033.safetensors
e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640  model-00009-of-00033.safetensors
5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017  model-00010-of-00033.safetensors'
BF16_NGRAM_SHARD11_RAW_SHA256='fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81'
BF16_NGRAM_EXTRACTED11_NAME='model-ngram-bf16-11.safetensors'
BF16_NGRAM_EXTRACTED11_SHA256='15c49a73ddea94af7d6e3b7ef0c343caddbbb25de974417b56a08634f04cbf4b'

# Pinned SHA-256 hashes for Qwen/Qwen4-35B-A3B-FP8 @ 4d35041fcd017a5608bd83bb65388757919d029c (33 shards + tokenizers).
TARGET_SHA256_MANIFEST='590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554  model-00001-of-00033.safetensors
1b259768572b67f4d552398fd02d9392c6b97541473bcac720cdfd80357d8a0d  model-00002-of-00033.safetensors
7232efe5ad1b509f5395b4161fb53de238432e35c72b0e97ff441ccac0840053  model-00003-of-00033.safetensors
4edb8b804706f1c2c079846688cdeb317cbd71517e5f66626a48f4e31899f3ca  model-00004-of-00033.safetensors
2f7cf2fbc45bb3a070e7a1fe06d351485a2ce24078a211986a6af3b68989aa1b  model-00005-of-00033.safetensors
65b02d642526b9c88498b226e6fe268ad28013e8885ed325847d1e49e758376d  model-00006-of-00033.safetensors
14c77631d60cf2bbcf18de77ed508943194b52a5653a3f1777d02fce7002f95f  model-00007-of-00033.safetensors
0c1f67f91b7427f3302d025fb83e82e06664c39dec09d894b2ac0014b78611a3  model-00008-of-00033.safetensors
f4e6292823969e6255073f9d4512ee1b9730ccf5514c1bbafc4beab2f39dbba6  model-00009-of-00033.safetensors
25bca5d4e2298594af8968bea60b4ca6031c2d7f97aafb47b41636114c349d8d  model-00010-of-00033.safetensors
dcf8a4a0de7b8ec037346419730efa457c6c9af816e0e1b7793c3e2f3612e3f8  model-00011-of-00033.safetensors
0fe1c383327a46b88fb6d5b575b625a9bf25de4186c2944186655846d6c4eef0  model-00012-of-00033.safetensors
1ccd75d58b0acbbcd293bf880ff22cd9410a2af8ae8cd0c3d7e506f57b085d8c  model-00013-of-00033.safetensors
7fedd361d91743099116970af1618aed011337eab391bc9ea4910cb3a485fee5  model-00014-of-00033.safetensors
1f701e139138ea97f8d78224f15a4238906cc8bdff7a636cf98e41159eabe6cb  model-00015-of-00033.safetensors
994f5895c63e83e04094fe0d1de00d1952c5d9fcf1ed6a0aa8e2456e54868027  model-00016-of-00033.safetensors
e18e5f4039ec4a64fa876679544cddde10a9391a229a42c3f49b73f7e825d5cf  model-00017-of-00033.safetensors
c8064280afc7f6f5db62a0b440fab295143bbb733206c70c0fdcc9ba03f34d25  model-00018-of-00033.safetensors
2638b74dec33c509cc40747582221690321afc7a137ad73e23e6b603033745da  model-00019-of-00033.safetensors
a7a852d73d7f667ec5dc8134e905aefc481bcaf37c59be99cc637cd76f5a1274  model-00020-of-00033.safetensors
b274bbd769a5336ae1d0349429d559f5d3856359be3bded0ae24b6801f055fb2  model-00021-of-00033.safetensors
4688193b50b7c161d9eec8c54517f7daa780efce5e55b6d91b2943bc430de7f4  model-00022-of-00033.safetensors
c0b41f8fdcea2908d02fb919d16251b13c7a8cb8e9ed0b474a5ec5dcf855f596  model-00023-of-00033.safetensors
0f751896eeb14d9a1d2b1d5e06d5bcff6286ac2dd9c42c6f19a53184c0d1b1ab  model-00024-of-00033.safetensors
1fcc83952a05816836530bce4eb7157a4205b88bb6f98a115b2b92c5ace8c9b9  model-00025-of-00033.safetensors
eea002917b42fc5943672758014f188b0367834ae89e05c25703580045292891  model-00026-of-00033.safetensors
99c8abd88da7007b948b3f247c7376b1fb57caf6cb2c6a47ccb68589f5820180  model-00027-of-00033.safetensors
90df3470c7652c5e9afd5a9b31df9dc249fd0d5e08314d50fde5f8bda69f81f5  model-00028-of-00033.safetensors
fb4b395a1b844972323c5d23963643b5a014373f0ed5ebe0f958e6bfdd0900f5  model-00029-of-00033.safetensors
056888b2ef57e7e69a7ca0af343189f766272c7984835fb486ba40edae4ffe92  model-00030-of-00033.safetensors
6385e3652e9c88b27815a6691cbae6fec1050d811df4241acfd972b3f8a62b13  model-00031-of-00033.safetensors
7ad456cde15e2595153a58985c5fc7adc7173f0d848b1b80d83d8cb65d4c82b7  model-00032-of-00033.safetensors
bce1b59b7063c104c42f02f646120f041233cf26f05ecaf59ad9e7207a96cc4c  model-00033-of-00033.safetensors
8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd  tiktoken.model
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  tokenizer-compat/tokenizer.json'
TARGET_META_SHA256_MANIFEST='fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f  config.json
fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc  generation_config.json
2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28  model.safetensors.index.json
905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15  tokenizer_config.json
316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9  tokenizer-compat/tokenizer_config.json
33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  tokenizer-compat/chat_template.jinja'
TARGET_SHARDS="${TARGET_SHARDS:-33}"

# The engine: TensorFold's Zig engine from ashhart/TensorFold at commit 3d0b1b50 plus this recipe's patches/*.patch.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-3d0b1b5043a04b595c9ec5241af0f731054613df}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-cgr.dev/chainguard/glibc-dynamic@sha256:4f076ea9e26eb05353ab8aa0af7c43f0f6086152a52dc30b212dbdd7147565c3}"
HF_CONTAINER_REPO="${HF_CONTAINER_REPO:-cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold}"
PREBUILT_IMAGE="${PREBUILT_IMAGE:-}"
BUILD_LOCAL="${BUILD_LOCAL:-0}"
LIBJPEG_TURBO_VERSION=3.1.4.1
LIBJPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
LIBWEBP_VERSION=1.6.0
LIBWEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
# libtfgrammar.so (structured output, required tool calls) is built from the patched tree over xgrammar v0.2.8.
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"
TF_TAG="main-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-qwen4:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    LC_ALL=C cat patches/*.patch 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE $RUNTIME_BASE_IMAGE jpeg-$LIBJPEG_TURBO_VERSION-$LIBJPEG_TURBO_SHA256 webp-$LIBWEBP_VERSION-$LIBWEBP_SHA256 xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF native-fp-$NATIVE_FP_DECODE"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-tf}"

SERVED_NAME="${SERVED_NAME:-$MODEL_LABEL}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
# Optional adaptive consensus + reliability proxy (proxy/qwen4_consensus_proxy.py).
# PROXY=0 (default): direct tensorfold-native on HOST:PORT.
# PROXY=1: container listens on 127.0.0.1:ENGINE_PORT (default 8889); host stdlib proxy listens on HOST:PORT.
PROXY="${PROXY:-0}"
ENGINE_PORT="${ENGINE_PORT:-8889}"
DEFAULT_CONSENSUS="${DEFAULT_CONSENSUS:-1}"
TOOL_CONSENSUS_N="${TOOL_CONSENSUS_N:-4}"
TOOL_CONSENSUS_RTOK="${TOOL_CONSENSUS_RTOK:-6000}"
TOOL_QUORUM_CANCEL="${TOOL_QUORUM_CANCEL:-1}"
PROXY_LOOP_GUARD="${PROXY_LOOP_GUARD:-1}"
CONTEXT_COMPACT="${CONTEXT_COMPACT:-1}"
CONSENSUS_PY_TOOL="${CONSENSUS_PY_TOOL:-0}"
# Optional serving preset (sets defaults for CONTEXT, PARALLEL and PROMPT_CACHE_GIB; explicit env/CLI values still win):
#   default : 1M x 4 streams, 12 GiB prompt cache (full native 1M window + 4-way concurrency)
#   512k    : 512K x 4 streams, 36 GiB prompt cache (best multi-session concurrent TTFT; 22+ warm GDN checkpoints)
#   1m-2x   : 1M x 2 streams, 36 GiB prompt cache (full 1M window + 36 GiB checkpoint cache for 1-2 sessions)
PRESET="${PRESET:-default}"
case "$PRESET" in
  default) _preset_ctx=1048576; _preset_par=4; _preset_cache=12 ;;
  512k)    _preset_ctx=524288;  _preset_par=4; _preset_cache=36 ;;
  1m-2x)   _preset_ctx=1048576; _preset_par=2; _preset_cache=36 ;;
  *)       _preset_ctx=1048576; _preset_par=4; _preset_cache=12 ;;
esac
CONTEXT="${CONTEXT:-$_preset_ctx}"
# Highest safe parallel stream count on a 121 GiB Spark at CONTEXT=1048576 (FP8 KV: 4 x 13.64 GiB + 37.72 GiB model).
PARALLEL="${PARALLEL:-$_preset_par}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# DRAFTS=1 drafts with DRAFTER; 0 passes --no-drafts.
DRAFTS="${DRAFTS:-1}"
# DRAFTER=dflash2 (default): RadixArk/Qwen4-35B-A3B-Dflash2, fetched into DRAFTER_DIR by scripts/fetch.sh and SHA-256
# checked, mounted read-only at /models/draft.
DRAFTER="${DRAFTER:-dflash2}"
[[ "$DRAFTER" == dflash2 ]] || { echo "DRAFTER is dflash2, not $DRAFTER" >&2; exit 1; }
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Qwen4-35B-A3B-Dflash2}"
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DRAFTER_REV="${DRAFTER_REV:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
DRAFTER_NAME="model.safetensors"
DRAFTER_SHA256="${DRAFTER_SHA256:-50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d}"
DRAFTER_META_SHA256_MANIFEST='62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  config.json'
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh drafter when the folder is incomplete
DFLASH2=0; [[ "$DRAFTS" == 1 && "$DRAFTER" == dflash2 ]] && DFLASH2=1

# What loading takes of MemAvailable (measured on Spark: model 37.72 GiB with DFlash2; FP8 PLE n-gram table via pread).
if [[ "$DFLASH2" == 1 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-39}"; else WEIGHTS_GIB="${WEIGHTS_GIB:-38}"; fi
drafts_label() { if [[ "$DRAFTS" != 1 ]]; then echo off; elif [[ "$DRAFTER" == dflash2 ]]; then echo DFlash2; else echo "$DRAFTER"; fi; }

# VISION=0 by default (text-only).
VISION="${VISION:-0}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"

THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
THINKING_BUDGET="${THINKING_BUDGET:-}"
THINKING_RESERVE="${THINKING_RESERVE:-}"
LOOP_GUARD="${LOOP_GUARD:-0}"
TOOL_THINK_CLOSE="${TOOL_THINK_CLOSE:-0}"
# Default 12 GiB prompt cache cap (~900k FP8 tokens) for 1M x 4, or 36 GiB under PRESET=512k / PRESET=1m-2x, plus
# 8 GiB OS reserve keeps weights + lanes + cache comfortably inside a 121.6 GiB Spark. Override via PROMPT_CACHE_GIB.
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-$_preset_cache}"
unset _preset_ctx _preset_par _preset_cache
# generation_config.json: do_sample=true, temperature=1.0, top_p=0.95, top_k=20.
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-8}"
export TENSORFOLD_NO_UPDATE_CHECK="${TENSORFOLD_NO_UPDATE_CHECK:-1}"
export TF_FLASHNEXT_PLE_IO="${TF_FLASHNEXT_PLE_IO:-pread}"
export TF_FLASHNEXT_WARM_AHEAD="${TF_FLASHNEXT_WARM_AHEAD:-1}"

# Target attention KV cache: fp8 (default, ~half the bytes of bf16 for 1M context) or bf16 (exact).
KV_DTYPE="${KV_DTYPE:-fp8}"

# One stream's cache at a CONTEXT-token window (10 full attention layers x 2 KV heads x 256 head_dim + QSA indexer
# + 30 linear states + 9 PLE tails; excludes DFlash2's fixed 2,048-position sliding window ring).
# Exact target KV bytes from the engine:
#   fp8 : 13,760 B/pos (10,560 K+V + 2,560 ikc + 640 pooled) + 64,536,576 B fixed = 13.50 GiB at 1M
#   bf16: 23,680 B/pos (20,480 K+V + 2,560 ikc + 640 pooled) + 64,536,576 B fixed = 23.19 GiB at 1M
kv_gib() {
  local ctx=${1:-$CONTEXT} kv=${2:-$KV_DTYPE} per=23680 fixed=64536576
  [[ "$kv" == fp8 ]] && per=13760
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  echo $(( (per * ctx + fixed + 1073741823) / 1073741824 ))
}
# MemAvailable a start needs: weights, every stream's window, scratch slack and the floor.
# Note: w=39 and rounded kv_gib=14 already carry +2.7 GiB over measured 92.28 GiB (37.72 + 4 x 13.64).
mem_need_gib() {
  local ctx=${1:-$CONTEXT} par=${2:-$PARALLEL} kv=${3:-$KV_DTYPE} d2=${4:-$DFLASH2}
  local w=38; [[ "$d2" == 1 ]] && w=39
  [[ "$par" =~ ^[0-9]+$ ]] || par=$PARALLEL
  echo $(( w + par * $(kv_gib "$ctx" "$kv") + 2 + MEM_FLOOR_GIB ))
}
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-qwen4}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/qwen4-35b-a3b-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-qwen4/logs}"
PROXY_PID_FILE="${PROXY_PID_FILE:-$STATE_DIR/proxy.pid}"
PROXY_LOG_FILE="${PROXY_LOG_FILE:-$LOG_DIR/proxy.log}"
# Local multi-stage build needs ~40 GB under Docker's root (NVIDIA CUDA/PyTorch builder + build cache);
# pulling a prebuilt slim 786.7 MB Chainguard runtime image via PREBUILT_IMAGE only needs ~2 GB.
IMAGE_FREE_GB="${IMAGE_FREE_GB:-40}"
PREBUILT_IMAGE_FREE_GB="${PREBUILT_IMAGE_FREE_GB:-2}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# Higher-priority paths in MODEL_DIR that would shadow verified tokenizer-compat/ files if present after prepare.sh
# (Patch 0005 checks root tokenizer.json, then MODEL_DIR/tokenizer/, before verified MODEL_DIR/tokenizer-compat/).
shadow_state() {
  local s="" f
  for f in tokenizer.json chat_template.jinja tokenizer; do
    [[ -e "$MODEL_DIR/$f" || -L "$MODEL_DIR/$f" ]] && s+="$f:present," || s+="$f:absent,"
  done
  echo "$s"
}
check_no_shadows() {
  local f
  for f in tokenizer.json chat_template.jinja tokenizer; do
    if [[ -e "$MODEL_DIR/$f" || -L "$MODEL_DIR/$f" ]]; then
      echo "unexpected $MODEL_DIR/$f would shadow verified tokenizer-compat/ files"
      return 1
    fi
  done
  return 0
}
# Resolve the live container's actual --host and --port from docker inspect (falls back to configured HOST/PORT).
live_endpoint() {
  local h="$HOST" p="$PORT" prev="" tok
  while IFS= read -r tok; do
    case "$prev" in
      --host) h="$tok"; prev=""; continue ;;
      --port) p="$tok"; prev=""; continue ;;
    esac
    case "$tok" in
      --host|--port) prev="$tok" ;;
      --host=*) h="${tok#*=}" ;;
      --port=*) p="${tok#*=}" ;;
    esac
  done < <(docker inspect --format '{{range .Config.Cmd}}{{println .}}{{end}}' "$CONTAINER_NAME" 2>/dev/null || true)
  printf '%s\t%s\n' "$h" "$p"
}

# Referent device, inode, size, nanosecond mtime/ctime of every manifest-pinned file (following symlinks via stat -L),
# plus shadow status and expected manifest digests: any change makes prepare.sh re-verify.
weights_stamp() {
  local f out="" rel
  local -a files=()
  while IFS= read -r rel; do
    [[ -n "$rel" ]] && files+=("$MODEL_DIR/$rel")
  done < <(printf '%s\n%s\n' "$TARGET_SHA256_MANIFEST" "$TARGET_META_SHA256_MANIFEST" | awk 'NF >= 2 { print $2 }')
  if [[ "$DFLASH2" == 1 ]]; then
    while IFS= read -r rel; do
      [[ -n "$rel" ]] && files+=("$DRAFTER_DIR/$rel")
    done < <(printf '%s\n' "$DRAFTER_META_SHA256_MANIFEST" | awk 'NF >= 2 { print $2 }')
    files+=("$DRAFTER_DIR/$DRAFTER_NAME")
  fi
  if [[ "$BF16_NGRAM" == 1 ]]; then
    while IFS= read -r rel; do
      [[ -n "$rel" ]] && files+=("$BF16_NGRAM_RAW_DIR/$rel")
    done < <(printf '%s\n' "$BF16_NGRAM_SHA256_MANIFEST" | awk 'NF >= 2 { print $2 }')
    files+=("$BF16_NGRAM_DIR/$BF16_NGRAM_EXTRACTED11_NAME")
    files+=("$BF16_NGRAM_DIR/model.safetensors.index.json" "$BF16_NGRAM_DIR/config.json")
  fi
  for f in "${files[@]}"; do
    out+="$(stat -L -c '%d:%i:%s:%.Y:%.Z' "$f" 2>/dev/null || echo missing) "
  done
  local meta_digest
  meta_digest=$(printf '%s\n%s\n%s\n%s\n%s\n%s\n' "$TARGET_SHA256_MANIFEST" "$TARGET_META_SHA256_MANIFEST" "$DRAFTER_SHA256" "$DRAFTER_META_SHA256_MANIFEST" "$BF16_NGRAM_SHA256_MANIFEST" "$BF16_NGRAM_EXTRACTED11_SHA256" | sha256sum | cut -c1-16)
  echo "dir=$MODEL_DIR rev=$MODEL_REV d2=$DFLASH2 d2dir=$DRAFTER_DIR d2rev=$DRAFTER_REV bf16ng=$BF16_NGRAM bf16raw=$BF16_NGRAM_RAW_DIR bf16dir=$BF16_NGRAM_DIR bf16rev=$BF16_NGRAM_REV shadows=$(shadow_state) manifest=$meta_digest $out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR@$MODEL_REV d2=$DFLASH2@$DRAFTER_REV bf16ng=$BF16_NGRAM@$BF16_NGRAM_REV $(weights_stamp)image=$label patches=$(image_hash)"
}
