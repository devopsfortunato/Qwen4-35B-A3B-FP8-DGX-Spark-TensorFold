#!/usr/bin/env bash
# Build, SBOM-scan, vulnerability-gate, sign, and publish the 3-layer 786.7 MB zero-CVE Chainguard runtime container
# to Hugging Face Xet OCI Container Registry (cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold) and attach the
# generated SBOMs, Grype report, and manifest digest to the matching GitHub Release.
#
# Usage: ./scripts/publish-container.sh [--tag <vX.Y.Z>] [--no-upload-release] [--skip-cosign] [--rebuild] [--dry-run]
#   DRY_RUN=1 ./scripts/publish-container.sh --tag v1.2.0
#   ./scripts/publish-container.sh --tag v1.2.0 --skip-cosign --no-upload-release
#
# Options:
#   --tag <vX.Y.Z>        Release tag to publish (default: git describe --tags --exact-match)
#   --no-upload-release   Skip uploading SBOM/Grype/digest artifacts to the GitHub Release
#   --skip-cosign         Skip keyless Cosign image signing and SPDX/CycloneDX OCI referrer attestations
#   --rebuild             Pass --no-cache when building the local verification image
#   --dry-run             Print the planned commands without building, scanning, pushing, or uploading (or set DRY_RUN=1)
#   -h, --help            Show this help text
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

TAG=""
UPLOAD_RELEASE=1
RUN_COSIGN=1
REBUILD=0
DRY=0
[[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

while (( $# > 0 )); do
  case "$1" in
    --tag)
      (( $# >= 2 )) || die "--tag requires a value (e.g. --tag v1.2.0)"
      TAG="$2"
      shift 2
      ;;
    --tag=*)
      TAG="${1#*=}"
      shift
      ;;
    --no-upload-release)
      UPLOAD_RELEASE=0
      shift
      ;;
    --skip-cosign)
      RUN_COSIGN=0
      shift
      ;;
    --rebuild)
      REBUILD=1
      shift
      ;;
    --dry-run)
      DRY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

if [[ -z "$TAG" ]]; then
  TAG=$(git describe --tags --exact-match 2>/dev/null || true)
  [[ -n "$TAG" ]] || die "no exact git tag on HEAD; pass --tag <vX.Y.Z>"
fi
[[ "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$ ]] ||
  die "invalid semantic version tag: $TAG"

EXPECTED_PATCHES=$(sed -n 's/^EXPECTED_PATCHES=\([0-9][0-9]*\)$/\1/p' scripts/prepare.sh | head -n 1)
[[ -n "$EXPECTED_PATCHES" ]] || die "could not parse EXPECTED_PATCHES from scripts/prepare.sh"
shopt -s nullglob
_patch_files=(patches/*.patch)
shopt -u nullglob
(( ${#_patch_files[@]} == EXPECTED_PATCHES )) ||
  die "expected exactly ${EXPECTED_PATCHES} patches/*.patch, found ${#_patch_files[@]}"

PATCHES_HASH=$(image_hash)
TAG_VERSION="${HF_CONTAINER_REPO}:${TAG}"
TAG_IMMUTABLE="${HF_CONTAINER_REPO}:${TF_TAG}-${PATCHES_HASH}"
TAG_LATEST="${HF_CONTAINER_REPO}:latest"

# Pinned Anchore Syft v1.57.2 and Grype v0.122.1 release tarballs (official GitHub release checksums).
SYFT_VERSION="1.57.2"
SYFT_SHA256_ARM64="8efe605309c98798e1ee0cffdcf8c05ca26819b4cd44c0b03650f1e963e9bdb6"
SYFT_SHA256_AMD64="ad92bd3ec1b94a3df01d4d0aec199afa9c42b72e86da436ff5f837914d32706b"
GRYPE_VERSION="0.122.1"
GRYPE_SHA256_ARM64="819e5be3d9516432fedb7b6b56df7306c3a16607606dfc05826eefbb00e471da"
GRYPE_SHA256_AMD64="f1ba7e2917ee1395618de20a98da0aa7c0fb1788927797651047c50502a37538"

TOOLS_DIR="$STATE_DIR/tools"
TOOLS_BIN="$TOOLS_DIR/bin"
DIST_DIR="dist"
SPDX_OUT="$DIST_DIR/image.spdx.json"
CDX_OUT="$DIST_DIR/image.cdx.json"
GRYPE_OUT="$DIST_DIR/grype-report.json"
DIGEST_OUT="$DIST_DIR/CONTAINER_DIGEST.txt"

detect_arch() {
  case "$(uname -m)" in
    aarch64|arm64) echo "arm64" ;;
    x86_64|amd64)  echo "amd64" ;;
    *) die "unsupported host architecture for syft/grype: $(uname -m)" ;;
  esac
}

ensure_tool() {
  local name=$1 ver=$2 sha_arm64=$3 sha_amd64=$4
  local existing
  if existing=$(command -v "$name" 2>/dev/null); then
    echo "$existing"
    return 0
  fi
  if [[ -x "$TOOLS_BIN/$name" ]]; then
    echo "$TOOLS_BIN/$name"
    return 0
  fi
  local arch sha archive url tmpdir
  arch=$(detect_arch)
  if [[ "$arch" == arm64 ]]; then sha="$sha_arm64"; else sha="$sha_amd64"; fi
  archive="${name}_${ver}_linux_${arch}.tar.gz"
  url="https://github.com/anchore/${name}/releases/download/v${ver}/${archive}"
  mkdir -p "$TOOLS_BIN"
  tmpdir=$(mktemp -d "$TOOLS_DIR/${name}.XXXXXX")
  log "Downloading pinned ${name} v${ver} (${arch}) into $TOOLS_BIN" >&2
  curl -fsSL --retry 3 --retry-delay 3 -o "$tmpdir/$archive" "$url"
  printf '%s  %s\n' "$sha" "$tmpdir/$archive" | sha256sum -c --quiet - || {
    rm -rf -- "$tmpdir"
    die "SHA-256 verification failed for $archive"
  }
  tar -xzf "$tmpdir/$archive" -C "$tmpdir" "$name"
  install -m 0755 "$tmpdir/$name" "$TOOLS_BIN/$name"
  rm -rf -- "$tmpdir"
  echo "$TOOLS_BIN/$name"
}

extract_dockerfile() {
  sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh | sed '1d;$d'
}

has_hf_containerd_push() {
  command -v hf >/dev/null 2>&1 &&
    hf containers --help >/dev/null 2>&1 &&
    docker info -f '{{.DriverStatus}}' 2>/dev/null | grep -qi 'containerd'
}

BUILD_ARGS=(
  --build-arg "BASE_IMAGE=$BASE_IMAGE"
  --build-arg "RUNTIME_BASE_IMAGE=$RUNTIME_BASE_IMAGE"
  --build-arg "TF_REPO=$TF_REPO"
  --build-arg "TF_REF=$TF_REF"
  --build-arg "ZIG_VERSION=$ZIG_VERSION"
  --build-arg "ZIG_SHA256=$ZIG_SHA256"
  --build-arg "LIBJPEG_TURBO_VERSION=$LIBJPEG_TURBO_VERSION"
  --build-arg "LIBJPEG_TURBO_SHA256=$LIBJPEG_TURBO_SHA256"
  --build-arg "LIBWEBP_VERSION=$LIBWEBP_VERSION"
  --build-arg "LIBWEBP_SHA256=$LIBWEBP_SHA256"
  --build-arg "XGRAMMAR_REPO=$XGRAMMAR_REPO"
  --build-arg "XGRAMMAR_TAG=$XGRAMMAR_TAG"
  --build-arg "XGRAMMAR_REF=$XGRAMMAR_REF"
  --build-arg "NATIVE_FP_DECODE=$NATIVE_FP_DECODE"
  --build-arg "PATCHES_HASH=$PATCHES_HASH"
  --build-arg "EXPECTED_PATCHES=$EXPECTED_PATCHES"
)

if (( DRY )); then
  _df_lines=$(extract_dockerfile | wc -l | tr -dc '0-9')
  (( _df_lines > 20 )) || die "failed to extract embedded Dockerfile from scripts/prepare.sh"
  _arch=$(detect_arch)
  _syft_sha="$SYFT_SHA256_AMD64"; [[ "$_arch" == arm64 ]] && _syft_sha="$SYFT_SHA256_ARM64"
  _grype_sha="$GRYPE_SHA256_AMD64"; [[ "$_arch" == arm64 ]] && _grype_sha="$GRYPE_SHA256_ARM64"
  if has_hf_containerd_push; then
    _push_mode="hf containers push (containerd-snapshotter detected)"
  else
    _push_mode="docker buildx build --output type=registry,compression=uncompressed,force-compression=true,oci-mediatypes=true (Xet-compatible uncompressed OCI)"
  fi
  log "DRY_RUN=1: planned container publish for tag $TAG (patches $PATCHES_HASH, $_df_lines Dockerfile lines)"
  cat <<EOF
[dry-run]
  Local image    : $IMAGE
  Runtime base   : $RUNTIME_BASE_IMAGE
  Builder base   : $BASE_IMAGE
  Target tags    : $TAG_VERSION
                   $TAG_IMMUTABLE
                   $TAG_LATEST
  1. Build       : docker build $( [[ $REBUILD -eq 1 ]] && echo "--no-cache " )-t $IMAGE <${#BUILD_ARGS[@]} build-arg flags> -f <scripts/prepare.sh DOCKERFILE> <ctx>
  2. Smoke check : docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native $IMAGE serve --help
  3. SBOM (Syft) : syft v${SYFT_VERSION} (${_arch}, sha256=${_syft_sha:0:12}...) -> $SPDX_OUT, $CDX_OUT
  4. CVE (Grype) : grype v${GRYPE_VERSION} (${_arch}, sha256=${_grype_sha:0:12}...) sbom:$CDX_OUT -o json --file $GRYPE_OUT --fail-on high
  5. Push (Xet)  : $_push_mode
                   write manifest digest -> $DIGEST_OUT
  6. Cosign      : $( (( RUN_COSIGN )) && echo "cosign sign + cosign attest (spdxjson, cyclonedx) on ${HF_CONTAINER_REPO}@<digest>" || echo "skipped (--skip-cosign)" )
  7. GH Release  : $( (( UPLOAD_RELEASE )) && echo "gh release upload $TAG $SPDX_OUT $CDX_OUT $GRYPE_OUT $DIGEST_OUT --clobber" || echo "skipped (--no-upload-release)" )
EOF
  exit 0
fi

command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon"
if (( RUN_COSIGN )); then
  command -v cosign >/dev/null || die "cosign is not installed (install cosign or pass --skip-cosign)"
fi
if (( UPLOAD_RELEASE )); then
  command -v gh >/dev/null || die "gh CLI is not installed (install gh or pass --no-upload-release)"
fi

mkdir -p "$STATE_DIR" "$DIST_DIR"
ctx=$(mktemp -d "$STATE_DIR/publish.XXXXXX")
trap 'rm -rf -- "$ctx"' EXIT
mkdir -p "$ctx/patches"
cp -- patches/*.patch "$ctx/patches/"
extract_dockerfile > "$ctx/Dockerfile"
[[ -s "$ctx/Dockerfile" ]] || die "failed to extract Dockerfile from scripts/prepare.sh"

log "Step 1/6: Building 3-layer Chainguard slim image $IMAGE (patches $PATCHES_HASH)"
nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
# shellcheck disable=SC2086  # DOCKER_BUILD_ARGS is a list of flags on purpose
docker build ${DOCKER_BUILD_ARGS:-} ${nocache[@]+"${nocache[@]}"} -t "$IMAGE" \
  "${BUILD_ARGS[@]}" -f "$ctx/Dockerfile" "$ctx"

log "Step 2/6: Verifying zero-shell binary smoke check and labels on $IMAGE"
got_patches=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
got_kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
got_runtime=$(docker image inspect -f '{{index .Config.Labels "tf.runtime"}}' "$IMAGE" 2>/dev/null || true)
[[ "$got_patches" == "$PATCHES_HASH" ]] || die "label tf.patches=${got_patches:-<empty>}, expected $PATCHES_HASH"
[[ "$got_kernels" == embedded ]] || die "label tf.kernels=${got_kernels:-<empty>}, expected embedded"
[[ "$got_runtime" == chainguard-glibc-dynamic ]] || die "label tf.runtime=${got_runtime:-<empty>}, expected chainguard-glibc-dynamic"
docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
  serve --help >/dev/null || die "$IMAGE failed zero-shell binary smoke check"
img_bytes=$(docker image inspect -f '{{.Size}}' "$IMAGE")
log "Verified $IMAGE (${img_bytes} bytes uncompressed, runtime=$got_runtime, patches=$got_patches)"

log "Step 3/6: Generating SPDX & CycloneDX SBOMs (Syft v${SYFT_VERSION}) and running Grype CVE gate (v${GRYPE_VERSION})"
SYFT_BIN=$(ensure_tool syft "$SYFT_VERSION" "$SYFT_SHA256_ARM64" "$SYFT_SHA256_AMD64")
GRYPE_BIN=$(ensure_tool grype "$GRYPE_VERSION" "$GRYPE_SHA256_ARM64" "$GRYPE_SHA256_AMD64")
"$SYFT_BIN" scan "docker:$IMAGE" -o "spdx-json=$SPDX_OUT" -o "cyclonedx-json=$CDX_OUT"
"$GRYPE_BIN" "sbom:$CDX_OUT" -o json --file "$GRYPE_OUT" --fail-on high ||
  die "Grype CVE gate failed (High or Critical vulnerability detected in $CDX_OUT; inspect $GRYPE_OUT)"
log "SBOMs written ($SPDX_OUT, $CDX_OUT) and Grype --fail-on high gate PASSED ($GRYPE_OUT)"

log "Step 4/6: Pushing uncompressed Xet-compatible OCI image to $HF_CONTAINER_REPO"
DIGEST=""
if has_hf_containerd_push; then
  log "Using hf containers push (containerd-snapshotter active)"
  docker tag "$IMAGE" "$TAG_VERSION"
  docker tag "$IMAGE" "$TAG_IMMUTABLE"
  docker tag "$IMAGE" "$TAG_LATEST"
  hf containers push "$TAG_VERSION"
  hf containers push "$TAG_IMMUTABLE"
  hf containers push "$TAG_LATEST"
  DIGEST=$(docker image inspect -f '{{range .RepoDigests}}{{println .}}{{end}}' "$TAG_VERSION" 2>/dev/null |
    awk -v repo="$HF_CONTAINER_REPO@" 'index($0, repo) == 1 { sub(/^.*@/, ""); print; exit }' || true)
else
  log "Using docker buildx build with uncompressed OCI output (overlay2 Xet-compatible push)"
  meta_json="$ctx/buildx-metadata.json"
  # shellcheck disable=SC2086  # DOCKER_BUILD_ARGS is a list of flags on purpose
  docker buildx build ${DOCKER_BUILD_ARGS:-} "${BUILD_ARGS[@]}" \
    -t "$TAG_VERSION" -t "$TAG_IMMUTABLE" -t "$TAG_LATEST" \
    --metadata-file "$meta_json" \
    --output "type=registry,compression=uncompressed,force-compression=true,oci-mediatypes=true" \
    -f "$ctx/Dockerfile" "$ctx"
  if [[ -s "$meta_json" ]]; then
    DIGEST=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("containerimage.digest",""))' "$meta_json" 2>/dev/null || true)
  fi
fi

if [[ ! "$DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  DIGEST=$(docker buildx imagetools inspect "$TAG_VERSION" --format '{{json .Manifest.Digest}}' 2>/dev/null | tr -d '"' || true)
fi
[[ "$DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] ||
  die "could not determine pushed manifest digest for $TAG_VERSION (got: ${DIGEST:-<empty>})"

DIGEST_REF="${HF_CONTAINER_REPO}@${DIGEST}"
printf '%s\n' "$DIGEST_REF" > "$DIGEST_OUT"
log "Pushed $DIGEST_REF (saved to $DIGEST_OUT)"

if (( RUN_COSIGN )); then
  log "Step 5/6: Signing and attesting $DIGEST_REF with keyless Cosign"
  cosign sign --yes "$DIGEST_REF"
  cosign attest --yes --predicate "$SPDX_OUT" --type spdxjson "$DIGEST_REF"
  cosign attest --yes --predicate "$CDX_OUT" --type cyclonedx "$DIGEST_REF"
  log "Cosign signature and SPDX/CycloneDX attestations attached to $DIGEST_REF"
else
  log "Step 5/6: Skipped Cosign signing/attestation (--skip-cosign)"
fi

if (( UPLOAD_RELEASE )); then
  log "Step 6/6: Uploading SBOMs, Grype report, and digest to GitHub Release $TAG"
  gh release upload "$TAG" "$SPDX_OUT" "$CDX_OUT" "$GRYPE_OUT" "$DIGEST_OUT" --clobber
  log "Uploaded $SPDX_OUT, $CDX_OUT, $GRYPE_OUT, $DIGEST_OUT to release $TAG"
else
  log "Step 6/6: Skipped GitHub Release upload (--no-upload-release)"
fi

log "Done. Published $DIGEST_REF for release $TAG."
