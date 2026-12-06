# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

## [1.2.0] - 2026-12-06

### Security & Container Hardening

- **3-Layer `786.7 MB` Zero-Shell Chainguard Runtime (`0` CVEs, `31.2×` smaller):**
  - Switched the final stage of `scripts/prepare.sh` from `nvcr.io/nvidia/pytorch:26.07-py3` (`24.58 GB`, `886` packages, `716` unique CVEs including `14` Critical and `119` High) to digest-pinned `cgr.dev/chainguard/glibc-dynamic@sha256:4f076ea9e26eb05353ab8aa0af7c43f0f6086152a52dc30b212dbdd7147565c3` (**`786.7 MB`** uncompressed / **`505.9 MB`** gzipped, **`-96.8%`**, **`7` packages**, **`0` CVEs** `0C/0H/0M/0L`, zero shell).
  - Structured into three Xet-friendly layers: (1) Chainguard `glibc-dynamic` (`~10.28 MB`), (2) immutable CUDA Attachment-A layer (`~612 MB`: concrete `libcublasLt.so.13.6.0.2` staged without glob dereferencing + relative `libcublasLt.so.13` symlink + `/usr/share/doc/nvidia-cuda-eula/copyright` for `VISION=1`), and (3) fast-changing app layer (`~164 MB`: `/opt/tensorfold/native` + `/opt/tensorfold/share` + `/usr/local/bin/tensorfold-native`, dropping `60.1 MB` of dead-weight `fatbin/`).
  - Updated `scripts/prepare.sh` binary smoke check for zero-shell execution (`--entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" serve --help`) and included `$RUNTIME_BASE_IMAGE` in `image_hash()`.
  - Added NVIDIA CUDA Toolkit EULA v13.5 Attachment A redistribution notice for `libcublasLt.so.13` and Chainguard runtime attribution to `NOTICE`.

### Supply Chain, Xet Registry & AI-BOM

- **Prebuilt Slim Pull (`scripts/config.sh`, `scripts/prepare.sh`):** Added `HF_CONTAINER_REPO` (`cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold`), optional digest-pinned `PREBUILT_IMAGE` pull path (`hf containers pull` when available else `docker pull`, requiring only `~2 GB` disk via `PREBUILT_IMAGE_FREE_GB=2` and enforcing `tf.patches` + `tf.kernels=embedded` label verification), and `BUILD_LOCAL=1` override.
- **Container Publisher & Vulnerability Gate (`scripts/publish-container.sh`):** Builds and verifies the 3-layer Chainguard image from `scripts/prepare.sh`'s embedded Dockerfile, downloads SHA-256-pinned `syft v1.57.2` and `grype v0.122.1`, emits `dist/image.spdx.json` and `dist/image.cdx.json`, fails on any High/Critical CVE (`--fail-on high`), pushes Xet-compatible uncompressed OCI layers (`:<tag>`, `:main-<ref>-<hash>`, `:latest`), captures `dist/CONTAINER_DIGEST.txt`, optionally signs/attests with keyless Cosign, and uploads artifacts to the GitHub Release (with `DRY_RUN=1` support).
- **Deterministic CycloneDX 1.6 Recipe + AI-BOM (`tools/generate_aibom.py`):** Zero-dependency Python stdlib generator covering all 3 pinned Hugging Face model checkpoints, TensorFold + all 14 `patches/*.patch` SHA-256 digests, builder and runtime base images, `libcublasLt.so.13`, and `HF_CONTAINER_REPO` (`12` top-level components, `85` unique `bom-ref`s, `130` hash entries; validated with `0` errors against official CycloneDX 1.6 JSON Schema).
- **CI/CD & GitHub Attestations (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.pre-commit-config.yaml`):** Added `scripts/publish-container.sh` to `bash -n`, `shellcheck -x`, and `100755` checks; added deterministic AI-BOM verification in CI; generated and published `dist/qwen4-spark-aibom.cdx.json` in `SHA256SUMS.txt` and GitHub Releases; added pinned `actions/attest` (`v4.2.2`) provenance and CycloneDX 1.6 SBOM attestations.

### Verification (DGX Spark, 6-Stage Apples-to-Apples: `786.7 MB` Chainguard `0`-CVE vs `24.58 GB` `v1.1.0`)

- **100.00% Token-for-Token Identical Quality (`0` token diff across 13.9M+ tokens):**
  - `tool-eval-bench 3.0.0` Hard Mode (`104` scenarios): **`91/100`** (`190/208 pts`, `89P/12Pt/3F`, `51,867` ctok / `604,950` total — `0` tok diff).
  - `sixcat-eval v0.9.0` (`challenge-v2`, `120` items, strict): **`75.8%`** (`6/6` categories exact, `5` trunc / `6` loops, `347,231` ctok — `0` tok diff).
  - `chronos-bench v0.2.0` (`chronos-rubric-2.3`, `77` tests): **`80/100`** (`123/154 pts`, `19/29` @ `100%`, `100.0%` abstention F1, `149,757` ctok / `13,407,751` total — `0` tok diff).
  - `1M` Needle Recall (`tools/needle.py`, `60%` depth): **`3/3 PASS`** (`200K` `47.42 s`, `512K` `136.93 s`, `900K` `298.38 s`).
  - Prefix cache, tools, exactness & vision: `prompt_reuse` **PASS (`99.3%`)**, `coder_audit` **PASS (`3/3` tools, `99.3%–99.5%` cache, `0.0%` bust)**, `tools/exact.py` & `--pad 3k` **PASS (`6/6` SHAs bit-identical, `463` & `510` drafts)**, live `VISION=1` JPEG & WebP verified.
- **Runtime & Throughput:** Loaded in **`65.0 s`** (`37.64 GiB` model, `12.0 GiB` prompt cache, `8` `.so` files mapped via host `libcuda.so.580.178.04`, `0 MiB` swap growth); `bench_streams` prose **`60.1 / 109.4 / 197.1 tok/s`**, code **`54.6 / 102.6 / 178.3 tok/s`**, `64K` prefill **`4,641 tok/s`** (`0.0%` delta), total 6-stage wall `7,600 s` vs `7,519 s` (`+1.08%`).

## [1.1.0] - 2026-12-06

### Performance

- **Blackwell `sm_121` Decode Optimizations (`patches/0013-decode-dflash-nvfp4-hc-cuts.patch`):**
  - On-device `nvfp4` quantization of DFlash2's private 5-layer drafter + private proposal `lm_head` (`434.6 MiB` arena, `-80 MiB` GPU UMA vs `v1.0.0`, target model weights 100% unmodified BF16/FP8; configurable via `TF_FLASHNEXT_DFLASH_QUANT=nvfp4|fp8g|hybrid|bf16`).
  - Calibrated per-stream DFlash2 chain-confidence cuts (`1:0.40, 2:0.45, 3:0.58, 4:0.70` when unset) matching Blackwell GB10 MoE row costs.
  - Bit-exact 1-wave decode kernels (`tf_hc_down_dec16/32`, fused `tf_hc_upmix_dec16/32`), `O(P/32)` warp-collective `plan_kernel`, 33-block `tf_route_logits_few`, zero-recapture settle graphs (`WINDOW_GRAPH_PARITY=1`, `GRAPH_TAIL=1`), parallel `.pread` + `GATHER_EARLY=1`, and pinned DFlash2 ingest staging (`0` SASS spills).
- **Blackwell `sm_121` Prefill Optimizations (`patches/0014-prefill-async-ple-qsa-hmma-hcn-one2.patch`):**
  - Single-pass 11-warp `fn_hcn_down_one2` (`144` regs, `0` spills, `-169 GB` DRAM @ 128K).
  - BF16 Tensor-Core `fn_qsa_scores_hmma` (`108` regs, `0` spills) replacing scalar FMA QSA indexer scoring (`+20%` @ 256K, `+41.6%` @ 900K).
  - Blackwell native `e4m3x2` FP8 KV8 widening, async double-buffered PLE chunk pipeline (eliminating `warmAhead` chunk stalls), and `WORLD==1` zero-slice skip in `fn_hc_writeback_slices` (`-41 GB` DRAM @ 128K).
- **Build (`scripts/prepare.sh`):** Bumped `EXPECTED_PATCHES=14` across host verification and Dockerfile build stage.

### Verification (DGX Spark, `BF16_NGRAM=1`, `PRESET=default`, vs `v1.0.0`)

- **Multi-stream decode (`tools/bench_streams.py`, `1 / 2 / 4` streams):** Prose **`60.9 / 111.4 / 200.8 tok/s`** (**`+16.7% / +13.1% / +10.0%`**); Code **`55.5 / 104.4 / 181.2 tok/s`** (**`+20.1% / +18.4% / +10.2%`**).
- **Cold prefill:** `bench_streams` `4K–64K` **`4,086 / 4,480 / 4,555 / 4,669 / 4,641 tok/s`** (**`+2.8%` to `+12.1%`**); `llm_context_benchmarks` `256K` prose **`4,152.6 pp`** (**`+20.2%`**, `62.8 s` vs `75.4 s`) and `256K` code **`4,065.4 pp`** (**`+19.0%`**, `61.1 s` vs `72.7 s`).
- **`1M` needle recall (`tools/needle.py`, `60%` depth, `3/3 PASS`):** `200K` **`47.31 s`** (`+15.7%`), `512K` **`137.56 s`** (`+28.8%`), `900K` **`293.26 s`** (**`+41.6%` / `-121.9 s` saved**); total Stage 5 wall `-2m50s`.
- **Zero Quality Drift:** `tool-eval-bench 3.0.0` Hard **`91/100`** (`190/208 pts`, exact match, `-40 s`), `sixcat-eval v0.9.0` **`75.8%`** (6/6 categories exact match, `5` trunc vs `6`, `37.2 tok/s` `+7.5%`), `chronos-bench v0.2.0` (`chronos-rubric-2.3`, `77` tests) **`80/100`** (`19/29` areas @ `100%`, TTFT `-48.0%`, mean decode `+25.0%`), `prompt_reuse` **PASS `99.3%`**, `coder_audit` **PASS**, `exact.py` & `exact.py --pad 3k` **PASS**.

## [1.0.0] - 2026-12-06

### Added

- **Single-command DGX Spark serving recipe** (`start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/fetch.sh`, `scripts/prepare.sh`) for [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`4d35041f`) on NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory) running [TensorFold](https://github.com/ashhart/TensorFold) (`tensorfold-native`, commit `3d0b1b50`) with `patches/0001`–`0012` and `libtfgrammar.so` (`xgrammar v0.2.8`).
- **Default unquantized BF16 n-gram PLE streaming (`BF16_NGRAM=1`, patch `0012`)**: downloads and SHA-256-verifies all 128 BF16 `ngram_embedding` shards from `Qwen/Qwen4-35B-A3B` (`849378c8`) and streams them directly from NVMe via zero-copy `pread` with **0 extra GPU VRAM** (`37.72 GiB` loaded model footprint). Set `BF16_NGRAM=0` to use the checkpoint's bundled FP8 PLE.
- **Native DFlash2 speculative decoding (`DRAFTS=1`, `DRAFTER=dflash2`)**: integrates [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`cb9d9b21`) with per-stream CUDA graph replay and `config.is_causal` attention masking (`patches/0004`, `0008`, `0010`, `0011`), verified 100% bit-exact against `--no-drafts`.
- **Serving presets (`PRESET`)** for tuning context window, stream concurrency, and Gated DeltaNet prompt-cache retention:
  - `PRESET=default`: `1M × 4` streams (`54.56 GiB` static FP8 KV lanes), `PROMPT_CACHE_GIB=12` (`~900K` cached FP8 tokens).
  - `PRESET=512k`: `512K × 4` streams (`27.76 GiB` static FP8 KV lanes), `PROMPT_CACHE_GIB=36` (best multi-session coding-agent TTFT; `VISION=1` compatible).
  - `PRESET=1m-2x`: `1M × 2` streams (`27.28 GiB` static FP8 KV lanes), `PROMPT_CACHE_GIB=36` (full 1M window for 1–2 heavy sessions).
- **Verification & benchmark suite (`tools/`)**: `exact.py`, `bench.py`, `bench_streams.py`, `needle.py`, `prompt_reuse.py`, and shared OpenAI-compatible client helpers (`client.py`).
- **CI/CD, secret scanning, and release automation**:
  - GitHub Actions CI (`.github/workflows/ci.yml`) running full-history Gitleaks secret scans, pre-commit static checks, `bash -n`, `shellcheck`, `python3 -m py_compile`, LF/executable-bit verification, patch sequence integrity checks, and Conventional Commits validation.
  - Automated gated release workflow (`.github/workflows/release.yml`) and release-notes taxonomy (`.github/release.yml`) producing structured Conventional Commit tag notes, release archives, and `SHA256SUMS.txt`.
  - Local guardrails via `.pre-commit-config.yaml`, `.gitleaks.toml`, `.gitattributes`, and `CONTRIBUTING.md`.

### Performance & Verification (DGX Spark, `BF16_NGRAM=1`, `PRESET=default`)

- **Quality & Token Efficiency (BF16 PLE vs FP8 PLE):**
  - `tool-eval-bench` `3.0.0` Hard Mode: **`91/100`** (`190/208 pts`, `1` safety warning vs `2`).
  - `sixcat-eval` `v0.9.0` (`challenge-v2`): **`75.8%`** (`+4.1 pp`, `code 75%` `+25 pp`, `-25.3%` fewer tokens).
  - `chronos-bench` `v0.1.0` (`chronos-rubric-2.2`): **`80/100`** (`14/20` areas at `100%`, `0.0%` parse failures, `100%` abstention F1).
  - Combined completion tokens across all 3 suites: **`503,426`** (**`-18.1%`** / `-111,314` tokens saved).
- **Speed, Long Context & Parity:**
  - Multi-stream decode (`1 / 2 / 4` streams): **`52.2 / 98.5 / 182.6 tok/s`** prose (`+9.5%` to `+11.3%` vs FP8 PLE) and **`46.2 / 88.2 / 164.5 tok/s`** code.
  - Cold prefill: **`4,216.8 tok/s`** peak (`8K` prose), **`3,455.7 tok/s`** (`256K` prose).
  - `1M` needle-in-a-haystack recall (`200K` / `512K` / `900K` at 60% depth): **`3/3 PASS`**.
  - Prefix cache reuse: **`99.3%–99.5%`** warm hit rate (`0.22–0.23 s` warm prefill), **`0.0%`** bust control.
  - DFlash2 & concurrent batch parity: **`100%` bit-exact**.

[Unreleased]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.0.0
