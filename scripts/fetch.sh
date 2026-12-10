#!/usr/bin/env bash
# Download the Qwen4-35B-A3B-FP8 checkpoint (Qwen/Qwen4-35B-A3B-FP8 @ 1207 MTP pinned revision) into MODEL_DIR,
# with `drafter` the opt-in DFlash2 draft model (RadixArk/Qwen4-35B-A3B-Dflash2, only needed when DRAFTER=dflash2) into DRAFTER_DIR,
# or with `bf16-ngram` the 128 unquantized BF16 ngram_embedding PLE shards from Qwen/Qwen4-35B-A3B into BF16_NGRAM_RAW_DIR / BF16_NGRAM_DIR.
# Atomic download to .part (resumable via curl -C -); verify SHA-256 of pinned files when present, retrying from offset 0 once on corrupt partial.
# Usage: scripts/fetch.sh [DIR]  |  scripts/fetch.sh drafter [DIR]  |  scripts/fetch.sh bf16-ngram [RAW_DIR] [OVERLAY_DIR]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

expected_sha256() {
  local rel=$1 manifest="$TARGET_SHA256_MANIFEST"
  if [[ "${2:-}" == drafter ]]; then
    if [[ "$rel" == "$DRAFTER_NAME" ]]; then echo "$DRAFTER_SHA256"; return 0; fi
    manifest="$DRAFTER_META_SHA256_MANIFEST"
  elif [[ "${2:-}" == bf16-ngram ]]; then
    if [[ "$rel" == "model-00011-of-00033.safetensors" ]]; then echo "$BF16_NGRAM_SHARD11_RAW_SHA256"; return 0; fi
    manifest="$BF16_NGRAM_SHA256_MANIFEST"
  else
    manifest="$TARGET_SHA256_MANIFEST"$'\n'"$TARGET_META_SHA256_MANIFEST"
  fi
  awk -v f="$rel" '$2 == f { print $1; exit }' <<< "$manifest"
}

EXTRACT_SHARD11=0
OVERLAY_DIR=""
if [[ "${1:-}" == drafter ]]; then
  KIND=drafter
  DIR="${2:-$DRAFTER_DIR}"
  REPO="$DRAFTER_REPO"
  REV="$DRAFTER_REV"
  FILES=(config.json README.md "$DRAFTER_NAME")
elif [[ "${1:-}" == bf16-ngram ]]; then
  KIND=bf16-ngram
  DIR="${2:-$BF16_NGRAM_RAW_DIR}"
  OVERLAY_DIR="${3:-$BF16_NGRAM_DIR}"
  REPO="$BF16_NGRAM_REPO"
  REV="$BF16_NGRAM_REV"
  FILES=()
  for i in $(seq -w 1 10); do
    FILES+=("model-000${i}-of-00033.safetensors")
  done
  if [[ ! -s "$OVERLAY_DIR/$BF16_NGRAM_EXTRACTED11_NAME" ]] || \
     [[ "$(sha256sum "$OVERLAY_DIR/$BF16_NGRAM_EXTRACTED11_NAME" | cut -d' ' -f1)" != "$BF16_NGRAM_EXTRACTED11_SHA256" ]]; then
    FILES+=("model-00011-of-00033.safetensors")
    EXTRACT_SHARD11=1
  fi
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
if [[ "$EXTRACT_SHARD11" == 1 ]]; then
  mkdir -p "$OVERLAY_DIR"
  log "extracting BF16 shard_120..127 into $OVERLAY_DIR/$BF16_NGRAM_EXTRACTED11_NAME"
  python3 -I - "$DIR/model-00011-of-00033.safetensors" "$OVERLAY_DIR/$BF16_NGRAM_EXTRACTED11_NAME" <<'PY'
import json, pathlib, struct, sys

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
with open(src, "rb") as f:
    hl = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hl).decode("utf-8"))
    data_start = 8 + hl
    keep = sorted(k for k in hdr if "ngram_embedding.shard_" in k)
    assert len(keep) == 8, f"expected 8 ngram shards in shard 11, found {len(keep)}"
    new_hdr = {}
    if "__metadata__" in hdr:
        new_hdr["__metadata__"] = hdr["__metadata__"]
    off = 0
    spans = []
    for k in keep:
        m = hdr[k]
        assert m["dtype"] == "BF16", f"expected BF16 for {k}, got {m['dtype']}"
        s0, s1 = m["data_offsets"]
        ln = s1 - s0
        new_hdr[k] = {"dtype": m["dtype"], "shape": m["shape"], "data_offsets": [off, off + ln]}
        spans.append((data_start + s0, ln))
        off += ln
    hb = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = dst.with_suffix(".safetensors.tmp")
    with open(tmp, "wb") as o:
        o.write(struct.pack("<Q", len(hb)))
        o.write(hb)
        buf = 16 * 1024 * 1024
        for pos, ln in spans:
            f.seek(pos)
            rem = ln
            while rem > 0:
                chunk = f.read(min(buf, rem))
                if not chunk:
                    raise RuntimeError("unexpected EOF extracting BF16 ngram shard 11")
                o.write(chunk)
                rem -= len(chunk)
    tmp.replace(dst)
PY
  got11=$(sha256sum "$OVERLAY_DIR/$BF16_NGRAM_EXTRACTED11_NAME" | cut -d' ' -f1)
  [[ "$got11" == "$BF16_NGRAM_EXTRACTED11_SHA256" ]] || \
    die "$BF16_NGRAM_EXTRACTED11_NAME SHA-256 mismatch ($got11 != $BF16_NGRAM_EXTRACTED11_SHA256)"
  rm -f "$DIR/model-00011-of-00033.safetensors"
  log "extracted and verified $BF16_NGRAM_EXTRACTED11_NAME (${got11:0:12}); removed raw model-00011"
fi
log "$REPO@${REV:0:12} is in $DIR"
