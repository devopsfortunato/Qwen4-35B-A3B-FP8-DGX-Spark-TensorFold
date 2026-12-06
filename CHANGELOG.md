# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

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

[Unreleased]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.0.0
