# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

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

[Unreleased]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.0.0
