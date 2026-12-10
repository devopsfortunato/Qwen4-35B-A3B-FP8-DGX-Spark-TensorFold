<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8 (`1207` MTP) + BF16 n-gram PLE</b> · 512K×4 / 1M×3 · patches <code>0001</code>–<code>0022</code> · 0-CVE Chainguard</sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

<p align="center">
  <img src="docs/benchmarks-bf16-ngram.png" alt="DGX Spark Benchmarks — Qwen4-35B-A3B-FP8 + BF16 n-gram PLE (v1.3.0)" width="760">
</p>

Serve **[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** (`1207` embedded MTP revision `96ea0a8503ca`) with **unquantized BF16 n-gram PLE** (from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)) on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine (`tensorfold-native`, commit `3d0b1b50`) plus `patches/0001`–`0022` in a 3-layer **787 MB zero-shell Chainguard `glibc-dynamic` runtime (`0` CVEs)** (31.2× smaller than the `24.58 GB` NVIDIA PyTorch builder base), with GPU-masked structured output and tool calling (`libtfgrammar.so`). See [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md) for the complete `v1.0.0 → v1.5.0` engineering log (every kept win and empirically rejected dead end).

- **Model:** hybrid Gated DeltaNet + GQA mixture-of-experts (`qwen4_moe`).
  - 35B parameters total, 3B active, plus 20B n-gram embedding (PLE) and 2B embedded `1207` MTP head.
  - 40 layers: 30 `linear_attention` (GDN, 16 key heads × 128, 32 value heads × 128) and 10 `full_attention` (GQA, 16 query heads / 2 KV heads × 256, QSA block indexer budget 2,048).
  - Each layer routes a token to 8 of 256 experts (`moe_intermediate_size=512`), plus a shared expert (`512`).
  - Native context window: **1,048,576** tokens (`max_position_embeddings=1048576`).
  - Official FP8 checkpoint (`96ea0a8503ca`, `quant_method="fp8"`, `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, `~56.07 GiB` on disk) paired by default (`BF16_NGRAM=1`) with all 128 unquantized **BF16 `ngram_embedding` PLE shards** (`~38.4 GiB` on NVMe, streamed via zero-copy `pread` in patch `0012` — **0 bytes extra GPU VRAM**). Set `BF16_NGRAM=0` to use the checkpoint's bundled FP8 PLE.
- **Default drafter (`DRAFTER=mtp`) & opt-in DFlash2 fallback (`DRAFTER=dflash2`):**
  - **Default (`DRAFTER=mtp`):** Uses the checkpoint's embedded **`1207` 2B Multi-Token Prediction (MTP) head** (`TF_FLASHNEXT_DRAFTS=4`, `TF_FLASHNEXT_DRAFTS_GREEDY=4`, omits `--drafter`), eliminating any separate drafter download while pushing prose decode to **`73.4 / 139.1 / 253.3 tok/s`** (`+19%` to `+27%`), `tool_choice="required"` 4-stream decode to **`323.1 tok/s`** (**`2.09×`** vs `v1.3.0`), and `64K`–`512K` long-context decode to **`82.24`–`58.40 tok/s`** (`+18%` to `+51%`) — **100% bit-exact** against `--no-drafts`.
  - **Opt-in fallback (`DRAFTER=dflash2`):** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (5 causal GQA layers, `0.40B`, `~0.74 GiB` on disk, on-device `nvfp4` runtime quant in `0013`), downloaded/mounted only when `DRAFTER=dflash2` is explicitly set. Pair with `SUFFIX_SPEC=1` (`0021`) for `+3.8%` faster code edits under DFlash2.
- **Blackwell `sm_121` kernel & reliability patches (`patches/0001`–`0022`, `0` SASS spills):**
  - **`0001`–`0012` (`v1.0.0`):** Official FP8 + `F32` scales, `1M` FP8 KV cache, native DFlash2, zero-copy NVMe BF16 n-gram PLE streaming (`+4.1 pp` SixCat, `-18.1%` completion tokens).
  - **`0013`–`0014` (`v1.1.0`):** On-device `nvfp4` DFlash2, 1-wave HC decode, single-pass `fn_hcn_down_one2`, BF16 Tensor-Core `fn_qsa_scores_hmma`, `e4m3x2` KV8, async double-buffered PLE (`+41.6%` on `900K` needle).
  - **`0015`–`0017` (`v1.3.0`):** 10-register GPU xgrammar row-mask kernel (`fn_row_mask`), eager `host_pool` + decode `POSIX_FADV_WILLNEED`, `fn_attn_fused_kv8_g8`, `solo=8192` prompt passes (`>5,000 tok/s` cold prefill).
  - **`0018`–`0020` (`v1.5.0`):** Two-stage soft thinking landing (`60%`/`85%`), post-`</think>` content loop guard, per-request `answer_max`, Qwen4 multi-turn tool repeat guard (`repeat_guard.zig`), and KV-prefix-safe elastic `--reasoning-effort auto` (`8192,16384,24576`) + `AUTO_THINK_LANDING` + post-`</think>` `ANSWER_TEMP=0.0` (`100%` no-op in pure default).
  - **`0021`–`0022` (`v1.5.0`):** Opt-in hybrid CPU tail n-gram suffix-lookup (`SUFFIX_SPEC=1`) and upstream TensorFold cherry-picks (`#7220` `snap_fork` **`50.5×` faster warm mid-message prefix fork** `6.06 s → 0.12 s / 99.9%`, `#7299` GB10 UMA boot memory settle, `#7249` `fn_qsa_select_cl` tightened to `cl=8` for `m <= 5`).
- **Default serving config (`PRESET=default` / `512k`):**
  - **`524,288`** tokens per stream (`CONTEXT=524288`), **`PARALLEL=4`** concurrent streams (`~7.71 GiB` each with `1207` MTP `KV_DTYPE=fp8`, `30.84 GiB` total), **`PROMPT_CACHE_GIB=36`** (`22+` warm GDN checkpoints, `VISION=1` compatible), **`TENSORFOLD_MEMORY_RESERVE_GIB=8`**, **`BF16_NGRAM=1`** (zero-copy BF16 PLE `pread`), and embedded `1207` MTP drafting (`DRAFTS=1`, `DRAFTER=mtp`, `TF_FLASHNEXT_DRAFTS=4`). Switch to `PRESET=1m-3x` (`1M × 3 + 12 GiB` cache) or `PRESET=1m-2x` (`1M × 2 + 36 GiB` cache) whenever you need the full `1,048,576`-token window.
  - SSD n-gram streaming: exports `TF_FLASHNEXT_PLE_IO=pread` and `TF_FLASHNEXT_WARM_AHEAD=1` by default so the BF16 PLE n-gram table streams directly from NVMe SSD without touching GPU VRAM or running an FP8 dequantization LUT.
  - Card sampling defaults: `TEMPERATURE=1.0`, `TOP_P=0.95`, `TOP_K=20`, `MAX_TOKENS=32768`.
  - Structured output (`response_format`) and required `tool_choice` via `libtfgrammar.so` (xgrammar `v0.2.8`, using `tokenizer-compat/tokenizer.json`).
- **One command:** `./start.sh` downloads the FP8 `1207` MTP target and BF16 n-gram PLE shards (no separate drafter download needed), builds the `sm_121` Docker image on the first run, verifies all SHA-256 hashes, and starts the server on port `8888`; `./stop.sh` stops it.

## Performance & Verification (Measured on NVIDIA DGX Spark)

Measured on a single DGX Spark (`121.6 GiB` unified memory, `KV_DTYPE=fp8`, `DRAFTER=mtp`, `TF_FLASHNEXT_DRAFTS=4`, `BF16_NGRAM=1`, **`v1.5.0`** 22-patch **`787 MB`** Chainguard `0`-CVE runtime):

- **`v1.5.0` Speedup Highlights (`1207` MTP + `patches/0018`–`0022` vs `v1.3.0` DFlash2):**
  - Multi-stream decode (`tools/bench_streams.py`, `1 / 2 / 4` streams):
    - Prose decode: **`73.4 / 139.1 / 253.3 tok/s`** (**`+19.1% / +23.9% / +27.0%`** vs `v1.3.0`).
    - Code decode: **`62.0 / 118.2 / 216.3 tok/s`** (**`+11.9% / +13.4% / +20.0%`** vs `v1.3.0`).
  - GPU-masked XGrammar structured output & tool calling (`tool_bench.py`, 100% bit-identical SHAs):
    - 4-stream `json_schema`: **`309.8 tok/s`** (**`+27.8%`** vs `v1.3.0`'s `242.5`).
    - 4-stream `tool_choice="required"`: **`323.1 tok/s`** (**`2.09×`** vs `v1.3.0`'s `154.7`!).
  - Long-context decode (`1207` MTP + `0022` `fn_qsa_select_cl`): **`82.24 tok/s`** @ `64K` (`+51.2%`), **`71.48 tok/s`** @ `128K` (`+38.1%`), **`62.41 tok/s`** @ `256K` (`+20.1%`), **`58.40 tok/s`** @ `512K` (`+17.7%`).
  - Warm mid-message prefix fork (`0022` `#7220` `snap_fork`): **`0.12 s / 99.9%`** vs `6.06 s / 0.0%` (**`50.5×` faster**).
  - Cold prefill & `1M` needle recall: `64K` **`4,723 tok/s`**, `256K` **`4,084 tok/s`**, `900K` Needle **`295.8 s`** (`3/3 PASS`, peak `55.4 GiB`).
- **4-Suite Quality & Reliability (`v1.5.0` Pure Default vs Smart `8K` `THINKING_GOVERNOR=auto`, `14.61M` Chronos `v0.3.0` corpus):**
  - **Pure Default (`THINKING_GOVERNOR=0`):** `tool-eval-bench 3.0.0` Hard **`91/100`** (`363 s`, `-25%` wall), `sixcat-eval v0.9.0` **`75.83%`** (`+24.1%` speed, exact 6/6 category parity), `chronos-bench v0.3.0` **`77/100`** (`42.7 tok/s` decode, `+50.9%`), `local-coding-eval` Core 6 `30/34`.
  - **Smart `8K` (`THINKING_GOVERNOR=auto`):** `tool-eval-bench 3.0.0` Hard **`91/100`** (`384 s`), `sixcat-eval v0.9.0` **`77.50%`** (**`+1.67 pp`**), `chronos-bench v0.3.0` **`87/100`** (**`+10 pts`**, `1` trunc, `43.0 tok/s`), `local-coding-eval` Core 6 **`35/38` (`92.1%`, `1,277 s`, `-30%`)**, all 4 suites in **`96.1 min`** (`-27.9%`).
- **Exactness, Tools, Cache & `0`-CVE Container:**
  - `tools/exact.py --prompts 2`: **PASS** (100% bit-identical SHAs across serial, `--no-drafts`, and concurrent execution).
  - `coder_audit.py`: **`TOOLS: PASS`** (`3/3`: single, parallel, multi-turn) and **`CACHE: HEALTHY`** (`99.3%` warm hit, `0.0%` bust).
  - Runtime image: **`787 MB`** (`7` packages, **`0` CVEs** via `syft v1.57.2` + `grype v0.122.1 --fail-on high`, zero shell, `31.2×` smaller than the `24.58 GB` builder base).
  - Full `v1.0.0 → v1.5.0` tables and rejected experiments live in [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md).

## Requirements

- An **NVIDIA DGX Spark** (or another GB10 system with 128 GB of unified memory, `aarch64`), with nothing else large in memory.
- Docker with the NVIDIA Container Toolkit, and your user in the `docker` group.
- ~2 GB free under Docker's root when pulling a prebuilt slim image (`PREBUILT_IMAGE`), or ~40 GB when building locally from source (`BUILD_LOCAL=1` / default when `PREBUILT_IMAGE` is unset), plus ~56.1 GiB (`60.2 GB`) for the FP8 `1207` MTP checkpoint and ~38.4 GiB for the default BF16 n-gram PLE shards (omit with `BF16_NGRAM=0`). Optional `DRAFTER=dflash2` adds ~0.8 GiB.

## Quick start

```bash
git clone https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git
cd Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold
./start.sh
```

On the first run, `./start.sh` does five things:
1. Downloads `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85`, `1207` embedded MTP) and the 128 unquantized BF16 `ngram_embedding` shards from `Qwen/Qwen4-35B-A3B` (`849378c8`, unless `BF16_NGRAM=0`), all resumable. (`RadixArk/Qwen4-35B-A3B-Dflash2` is only downloaded if you set `DRAFTER=dflash2`.)
2. Builds `tensorfold-qwen4:main-3d0b1b5` with `patches/0001`–`0022` and kernels embedded for `sm_121`.
3. Verifies SHA-256 hashes for all 33 FP8 shards, all BF16 n-gram shards, metadata, `tiktoken.model`, and `tokenizer-compat/tokenizer.json`.
4. Launches `tensorfold-native serve` on port `8888` (`512K × 4 + 36 GiB` cache, `1207` MTP `DRAFTS=4`).
5. Runs a chat completion smoke test.

Override settings with environment variables or a `.env` file next to `start.sh`:

```bash
./start.sh restart                           # restart (512K x 4 + 36 GiB cache, 1207 MTP)
PRESET=1m-3x ./start.sh restart              # 1M x 3 + 12 GiB prompt cache (full 1M window, RESERVE=8 safe)
PRESET=1m-2x ./start.sh restart              # 1M x 2 + 36 GiB prompt cache (full 1M window, 1-2 sessions)
THINKING_GOVERNOR=auto ./start.sh restart    # Smart 8K elastic governor (effort=auto 8K/16K/24K, soft landing, answer_temp=0.0)
THINKING_GOVERNOR=1 ./start.sh restart       # Fixed 8192 Pareto governor (B=8192, R=4096, loop-guard, tool-think-close)
DRAFTER=dflash2 SUFFIX_SPEC=1 ./start.sh restart  # opt-in DFlash2 fallback + CPU suffix-lookup speculation
BF16_NGRAM=0 ./start.sh restart              # use bundled FP8 PLE (~56 GiB disk, skips BF16 ngram shards)
PARALLEL=2 KV_DTYPE=bf16 ./start.sh restart  # exact BF16 KV cache
DRAFTS=0 ./start.sh restart                  # disable speculative drafting (--no-drafts)
./stop.sh                                    # stop the container
docker logs -f qwen4-35b-a3b-tf              # follow server logs
curl -s http://<spark-address>:8888/health
```

- `FOREGROUND=1 ./start.sh` stays attached.
- `DRY_RUN=1 ./start.sh` prints the `docker run` command without creating, stopping, or starting anything.
- Extra arguments pass straight to `tensorfold-native serve` (`./start.sh restart --context 262144`).

### Serving geometry presets (`PRESET`)

With `1207` embedded MTP (`~7.71 GiB/lane` at `512K`, `~15.10 GiB/lane` at `1M` in FP8), `PRESET=default` (`512K × 4 + 36 GiB` cache) keeps static lane KV at `30.84 GiB` so the full `36 GiB` GDN checkpoint cache (`22+` warm checkpoints) fits cleanly with `TENSORFOLD_MEMORY_RESERVE_GIB=8` and `VISION=1` on every DGX Spark. Switch to `1m-3x` or `1m-2x` whenever a session needs the full `1,048,576`-token window:

| Preset | `CONTEXT` | `PARALLEL` | `PROMPT_CACHE_GIB` | Static lane KV (`fp8`, `1207` MTP) | Best for |
| --- | ---: | ---: | ---: | ---: | --- |
| `default` / `512k` | `524288` | `4` | `36` | `30.84 GiB` (`7.71`/lane) | **Recommended default** — multi-session coding agents, `22+` warm GDN checkpoints, `VISION=1` & `RESERVE=8` safe |
| `1m-3x` | `1048576` | `3` | `12` | `45.29 GiB` (`15.10`/lane) | Full native `1M` window with `3` concurrent streams (`RESERVE=8` safe with `1207` MTP) |
| `1m-2x` | `1048576` | `2` | `36` | `30.20 GiB` (`15.10`/lane) | `1–2` concurrent sessions needing the full `1M` window plus a `36 GiB` prompt cache |

Explicit `CONTEXT`, `PARALLEL`, or `PROMPT_CACHE_GIB` values still override the selected preset (for example, `PRESET=1m-3x PROMPT_CACHE_GIB=16 ./start.sh restart`).

### Opt-in thinking governors (`THINKING_GOVERNOR=0 | 1 | auto`)

By default (`THINKING_GOVERNOR=0`), serving uses **100% uncapped parity** (zero governor flags). Two opt-in engine-native governor modes (`patches/0018`–`0020`) are built in:

- **`THINKING_GOVERNOR=auto` (Smart `8K` elastic — recommended when opting in):** Sets `REASONING_EFFORT=auto`, `THINKING_RESERVE=4096`, `LOOP_GUARD=1`, `TOOL_THINK_CLOSE=1`, and exports `TF_QWEN4_AUTO_THINK_LANDING=1`, `TF_QWEN4_ANSWER_TEMP=0.0`, `TF_QWEN4_ADAPTIVE_TIERS=8192,16384,24576`. KV-prefix-safe (`99.87%` cache reuse), promotes `8K → 16K → 24K` mid-stream on hard coding while landing softly before `max_tokens` and switching to `temp=0.0` post-`</think>`.
- **`THINKING_GOVERNOR=1` (Fixed `8192` Pareto):** Sets `THINKING_BUDGET=8192`, `THINKING_RESERVE=4096`, `LOOP_GUARD=1`, `TOOL_THINK_CLOSE=1` with two-stage soft thinking landing (`60%`/`85%`) from patch `0018`.

Both modes compose cleanly with every `PRESET` (`default`, `512k`, `1m-3x`, `1m-2x`), and explicit individual overrides always win — including passing an empty value (`THINKING_BUDGET=""` or `REASONING_EFFORT=""`):

```bash
THINKING_GOVERNOR=auto ./start.sh restart
THINKING_GOVERNOR=1 ./start.sh restart
PRESET=1m-3x THINKING_GOVERNOR=auto ./start.sh restart
THINKING_GOVERNOR=1 THINKING_BUDGET="" ./start.sh restart             # keep R=4096, LG=1, TTC=1; uncap budget
THINKING_GOVERNOR=auto TF_QWEN4_ANSWER_TEMP=0.2 ./start.sh restart    # override post-</think> temperature
```

Verified `v1.5.0` comparison (`1207` MTP `DRAFTS=4`, `BF16_NGRAM=1`, `14.61M` Chronos `v0.3.0` corpus, DGX Spark):

| Metric | Pure Default (`THINKING_GOVERNOR=0`) | Smart `8K` (`THINKING_GOVERNOR=auto`) |
| --- | --- | --- |
| `tool-eval-bench` `3.0.0` Hard | **`91/100`** (`363 s`, `-25%` wall vs `v1.3.0`) | **`91/100`** (`384 s`) |
| `sixcat-eval` `v0.9.0` (`challenge-v2`) | `75.83%` (`+24.1%` speed vs `v1.3.0`) | **`77.50%`** (**`+1.67 pp`**) |
| `chronos-bench` `v0.3.0` (`14.61M` corpus) | `77/100` (`42.7 tok/s` decode, `+50.9%`) | **`87/100`** (**`+10 pts`**, `1` trunc, `43.0 tok/s`) |
| `local-coding-eval` Core 6 (`high`) | `30/34` | **`35/38` (`92.1%`, `1,277 s`, `-30%`)** |
| **4-Suite Total Wall Time** | `133.2 min` | **`96.1 min` (`-27.9%`)** |

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment (`PARALLEL=2 ./start.sh restart`) or from `.env` (the environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `PRESET` | `default` | `default` / `512k` (`512K × 4`, `36 GiB` cache), `1m-3x` (`1M × 3`, `12 GiB` cache), or `1m-2x` (`1M × 2`, `36 GiB` cache); explicit `CONTEXT`/`PARALLEL`/`PROMPT_CACHE_GIB` win |
| `MODEL_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8` | FP8 `1207` MTP checkpoint folder (`96ea0a8503ca`) |
| `BF16_NGRAM` | `1` | `1`: stream unquantized BF16 n-gram PLE shards (default); `0`: bundled FP8 PLE |
| `BF16_NGRAM_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8-bf16ngram` | assembled BF16 n-gram overlay mounted at `/models/qwen4` when `BF16_NGRAM=1` |
| `DRAFTER` | `mtp` | `mtp`: embedded `1207` MTP (`TF_FLASHNEXT_DRAFTS=4`, zero extra download); `dflash2`: opt-in RadixArk DFlash2 fallback |
| `DRAFTER_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-Dflash2` | DFlash2 folder (only fetched/mounted when `DRAFTER=dflash2`) |
| `SUFFIX_SPEC` | `0` | opt-in `1`: enable hybrid CPU tail n-gram suffix-lookup (`TF_QWEN4_SUFFIX_SPEC=1`, patch `0021`; useful with `DRAFTER=dflash2`) |
| `CONTEXT` | `524288` | prompt + reply window per stream (up to `1048576`) |
| `PARALLEL` | `4` | concurrent request slots (`~7.71 GiB` each at `512K` `fp8` KV with `1207` MTP) |
| `KV_DTYPE` | `fp8` | target KV cache: `fp8` or `bf16` (exact) |
| `PROMPT_CACHE_GIB` | `36` | device prompt-cache cap in GiB (`0` disables) |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | unified memory held in reserve for the OS |
| `DRAFTS` | `1` | `1`: draft with `DRAFTER`; `0`: `--no-drafts` |
| `THINKING` | `1` | `1`: `--thinking`; `0`: `--no-thinking` |
| `THINKING_GOVERNOR` | `0` | `0` (uncapped default), `1` (Fixed `8192` Pareto: `B=8192, R=4096, LG=1, TTC=1`), or `auto` (Smart `8K` elastic: `effort=auto 8K/16K/24K`, `AUTO_THINK_LANDING=1`, `ANSWER_TEMP=0.0`); explicit overrides win |
| `REASONING_EFFORT` | unset (`auto` if `THINKING_GOVERNOR=auto`) | optional `auto`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` |
| `THINKING_BUDGET` / `THINKING_RESERVE` | unset (`8192`/`4096` if governor) | optional reasoning token cap / visible-reply reserve |
| `LOOP_GUARD` / `TOOL_THINK_CLOSE` | `0` (`1` if governor) | optional `1`: enable `--loop-guard` (verbatim + content + multi-turn repeat guard) / `--tool-think-close` |
| `MAX_TOKENS` | `32768` | default completion token cap |
| `TEMPERATURE` | `1.0` | default sampling temperature |
| `TOP_P` | `0.95` | default top-p |
| `TOP_K` | `20` | default top-k |
| `PORT` | `8888` | HTTP server port |
| `RUNTIME_BASE_IMAGE` | `cgr.dev/chainguard/glibc-dynamic@sha256:4f076ea9...` | digest-pinned zero-shell Chainguard `linux/arm64` runtime base (`0` CVEs) |
| `HF_CONTAINER_REPO` | `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold` | Hugging Face Xet OCI container registry repository |
| `PREBUILT_IMAGE` | unset | optional digest-pinned `cr.hf.co/...@sha256:...` image to pull instead of building locally (`tf.patches` and `tf.kernels=embedded` verified) |
| `BUILD_LOCAL` | `0` | set `1` to force a local multi-stage Docker build even when `PREBUILT_IMAGE` is set |

## Container Runtime, Supply Chain & SBOM / AI-BOM

- **3-layer Xet-friendly `787.3 MB` `0`-CVE runtime:** `scripts/prepare.sh` compiles `tensorfold-native` (with `sm_121` kernels embedded), `libtfgrammar.so`, and JPEG/WebP codecs inside the pinned `nvcr.io/nvidia/pytorch:26.07-py3` builder stage and packages only three runtime layers onto digest-pinned `cgr.dev/chainguard/glibc-dynamic` (zero shell, 7 packages, `0` CVEs vs `716` CVEs / `24.58 GB` baseline):
  1. Chainguard `glibc-dynamic` (`~10.28 MB`)
  2. Immutable CUDA Attachment-A layer (`~612 MB`: concrete `libcublasLt.so.13.6.0.2` + `libcublasLt.so.13` symlink + `/usr/share/doc/nvidia-cuda-eula/copyright` for `VISION=1`)
  3. Fast-changing app layer (`~165 MB`: `/opt/tensorfold/native` + `/opt/tensorfold/share`, omitting dead-weight `fatbin/`)
- **Using a prebuilt slim image:** Set `PREBUILT_IMAGE` to a digest-pinned image from `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold` (`~2 GB` disk needed; uses `hf containers pull` if available, else `docker pull`, and verifies `tf.patches` + `tf.kernels=embedded`):

```bash
PREBUILT_IMAGE="cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold@sha256:<digest>" ./start.sh
BUILD_LOCAL=1 ./start.sh   # force local multi-stage build
```

- **Publishing, SBOM & CVE gating (`scripts/publish-container.sh`):** Builds and verifies the 3-layer Chainguard image, generates SPDX + CycloneDX SBOMs (`syft v1.57.2`), enforces a zero High/Critical CVE gate (`grype v0.122.1 --fail-on high`), pushes Xet-compatible uncompressed OCI layers to `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold`, optionally signs and attests with keyless Cosign, and uploads SBOMs + digest to the GitHub Release:

```bash
DRY_RUN=1 ./scripts/publish-container.sh --tag v1.5.0
./scripts/publish-container.sh --tag v1.5.0
```

- **Deterministic CycloneDX 1.6 Recipe + AI-BOM (`tools/generate_aibom.py`):** Stdlib-only generator covering all pinned Hugging Face model shards (target FP8, BF16 n-gram PLE overlay, DFlash2), TensorFold + all `patches/*.patch` SHA-256 digests, build/runtime base images, `libcublasLt.so.13`, and `HF_CONTAINER_REPO`. Generated and attested automatically in `.github/workflows/release.yml`:

```bash
python3 tools/generate_aibom.py --deterministic -o dist/qwen4-spark-aibom.cdx.json
```

## Checks

Run the verification and coding-eval suite in `tools/` against the running server:

```bash
python3 tools/exact.py
python3 tools/exact.py --pad 3k
python3 tools/bench_streams.py http://127.0.0.1:8888
python3 tools/needle.py spark 200k
python3 tools/prompt_reuse.py 30000 4 --other

# MiaAI-Lab/local-coding-eval (Core 6 default on aarch64 DGX Spark; HARD-51 is x86_64-only)
python3 tools/local_coding_eval.py --dry-run
python3 tools/local_coding_eval.py --self-check --arm qwen4_default_high --reasoning-effort high
```

`tools/local_coding_eval.py` clones/updates [`MiaAI-Lab/local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (pinned default ref `80e940c`, overridable via `--ref`) into `~/.cache/qwen4-local-coding-eval`, builds `bench-runner:latest` natively on the host architecture when missing, auto-discovers the server URL and model via `tools/client.py`, runs Core 6 (or `--tasks suite12` / custom comma-separated IDs), and prints a per-task + aggregate summary table.
