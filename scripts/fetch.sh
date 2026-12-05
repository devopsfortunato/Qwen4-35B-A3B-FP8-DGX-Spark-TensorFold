#!/usr/bin/env bash
# Download the Qwen4-35B-A3B-FP8 checkpoint (Qwen/Qwen4-35B-A3B-FP8 at a pinned revision) into MODEL_DIR,
# or with `drafter` the DFlash2 draft model (RadixArk/Qwen4-35B-A3B-Dflash2 at a pinned revision) into DRAFTER_DIR.
# Atomic download to .part (resumable via curl -C -); verify SHA-256 of pinned files when present, retrying from offset 0 once on corrupt partial.
# Usage: scripts/fetch.sh [DIR]  |  scripts/fetch.sh drafter [DIR]   (HF_TOKEN is sent when set; both repos are public)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

expected_sha256() {
  local rel=$1 manifest="$TARGET_SHA256_MANIFEST"
  if [[ "${2:-}" == drafter ]]; then
    if [[ "$rel" == "$DRAFTER_NAME" ]]; then echo "$DRAFTER_SHA256"; return 0; fi
    manifest="$DRAFTER_META_SHA256_MANIFEST"
  else
    manifest="$TARGET_SHA256_MANIFEST"$'\n'"$TARGET_META_SHA256_MANIFEST"
  fi
  awk -v f="$rel" '$2 == f { print $1; exit }' <<< "$manifest"
}

if [[ "${1:-}" == drafter ]]; then
  KIND=drafter
  DIR="${2:-$DRAFTER_DIR}"
  REPO="$DRAFTER_REPO"
  REV="$DRAFTER_REV"
  FILES=(config.json README.md "$DRAFTER_NAME")
else
  KIND=target
  DIR="${1:-$MODEL_DIR}"
  REPO="${HF_REPO:-$MODEL_REPO}"
  REV="${HF_REVISION:-$MODEL_REV}"
  FILES=(
    LICENSE README-tokenizer.md README.md
    config.json configuration.json encoding_qwen4.py generation_config.json
    model.safetensors.index.json preprocessor_config.json processing_qwen4.py
    processor_config.json qwen4_detector.py tiktoken.model tokenization_qwen4.py
    tokenizer_config.json video_preprocessor_config.json
    tokenizer-compat/chat_template.jinja tokenizer-compat/merges.txt
    tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json
    tokenizer-compat/vocab.json
  )
  for i in $(seq -w 1 33); do
    FILES+=("model-000${i}-of-00033.safetensors")
  done
fi
AUTH=(); [[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
mkdir -p "$DIR"
for f in "${FILES[@]}"; do
  mkdir -p "$DIR/$(dirname "$f")"
  dst="$DIR/$f"
  part="$dst.part"
  url="https://huggingface.co/$REPO/resolve/$REV/$f"
  want=$(expected_sha256 "$f" "$KIND")
  if [[ -f "$dst" && -s "$dst" ]]; then
    if [[ -z "$want" ]] || [[ "$(sha256sum "$dst" | cut -d' ' -f1)" == "$want" ]]; then
      continue
    fi
    warn "$f failed SHA-256 check; re-fetching cleanly"
  fi
  log "fetching $f"
  if ! curl -fL --retry 5 --retry-delay 5 -C - ${AUTH[@]+"${AUTH[@]}"} -o "$part" "$url"; then
    rm -f "$part"
    curl -fL --retry 5 --retry-delay 5 ${AUTH[@]+"${AUTH[@]}"} -o "$part" "$url" \
      || die "could not fetch $f from $REPO@${REV:0:12}"
  fi
  if [[ -n "$want" ]]; then
    got=$(sha256sum "$part" | cut -d' ' -f1)
    if [[ "$got" != "$want" ]]; then
      warn "$f partial checksum mismatch ($got != $want); retrying from offset 0"
      rm -f "$part"
      curl -fL --retry 5 --retry-delay 5 ${AUTH[@]+"${AUTH[@]}"} -o "$part" "$url" \
        || die "could not fetch $f from $REPO@${REV:0:12}"
      got=$(sha256sum "$part" | cut -d' ' -f1)
      [[ "$got" == "$want" ]] || { rm -f "$part"; die "$f SHA-256 mismatch ($got != $want)"; }
    fi
  fi
  mv -f "$part" "$dst"
done
log "$REPO@${REV:0:12} is in $DIR"
