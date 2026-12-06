<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8 + BF16 n-gram PLE</b> · 1M context · DFlash2 NVFP4 · patches <code>0001</code>–<code>0014</code></sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

<p align="center">
  <img src="docs/benchmarks-bf16-ngram.png" alt="DGX Spark Benchmarks — Qwen4-35B-A3B-FP8 + BF16 n-gram PLE (v1.2.0)" width="760">
</p>

Serve **[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** with **unquantized BF16 n-gram PLE** (from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)) on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine (`tensorfold-native`, commit `3d0b1b50`) plus `patches/0001`–`0014` in a 3-layer **786.7 MB zero-shell Chainguard `glibc-dynamic` runtime (`0` CVEs)** (31.2× smaller than the `24.58 GB` NVIDIA PyTorch builder base), with structured output and tool calling (`libtfgrammar.so`).

- **Model:** hybrid Gated DeltaNet + GQA mixture-of-experts (`qwen4_moe`).
  - 35B parameters total, 3B active, plus 20B n-gram embedding (PLE) and 2B MTP.
  - 40 layers: 30 `linear_attention` (GDN, 16 key heads × 128, 32 value heads × 128) and 10 `full_attention` (GQA, 16 query heads / 2 KV heads × 256, QSA block indexer budget 2,048).
  - Each layer routes a token to 8 of 256 experts (`moe_intermediate_size=512`), plus a shared expert (`512`).
  - Native context window: **1,048,576** tokens (`max_position_embeddings=1048576`).
  - Official FP8 checkpoint (`quant_method="fp8"`, `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, `~56.07 GiB` on disk) paired by default (`BF16_NGRAM=1`) with all 128 unquantized **BF16 `ngram_embedding` PLE shards** (`~38.4 GiB` on NVMe, streamed via zero-copy `pread` in patch `0012` — **0 bytes extra GPU VRAM**; engine reports `37.64 GiB` loaded with `0013` DFlash2 `nvfp4`, `-80 MiB` vs `v1.0.0`). Set `BF16_NGRAM=0` to use the checkpoint's bundled FP8 PLE.
- **Default drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), a DFlash2 block-diffusion draft model (5 causal GQA layers, `is_causal=true`, 0.40B parameters, `~0.74 GiB` BF16 on disk).
  - One pass drafts a block of 7 tokens (`block_size=8`: 1 anchor + 7 proposals) from target hidden states at layers `[19, 23, 27, 31, 35]` with a rank-256 top-16 candidate selector and a 2,048-token sliding window.
  - Patches `0004` + `0008` + `0010` + `0011` + `0013` run it natively in the engine (`--drafter /models/draft`) with on-device `nvfp4` quantization of DFlash2's private proposal weights + proposal `lm_head` (`434.6 MiB` arena, target weights 100% unmodified), calibrated per-stream chain cuts (`1:0.40, 2:0.45, 3:0.58, 4:0.70`), per-stream CUDA graph replay, and `config.is_causal` attention masking. The unmodified target verifies every draft, so outputs match `--no-drafts` bit-for-bit.
- **Blackwell `sm_121` kernel optimizations (`v1.1.0`, patches `0013` + `0014`):**
  - **`0013` Decode (`+10%` to `+20%` decode, `-80 MiB` UMA, `0` spills):** On-device `nvfp4` quantization of DFlash2's private 5L + proposal `lm_head` (configurable via `TF_FLASHNEXT_DFLASH_QUANT=nvfp4|fp8g|hybrid|bf16`), calibrated per-stream draft cuts (`1:0.40, 2:0.45, 3:0.58, 4:0.70`), bit-exact 1-wave `tf_hc_down_dec16/32` & fused `tf_hc_upmix_dec16/32`, `O(P/32)` warp-collective `plan_kernel` & 33-block `tf_route_logits_few`, zero-recapture settle graphs (`WINDOW_GRAPH_PARITY=1`, `GRAPH_TAIL=1`), parallel `.pread` + `GATHER_EARLY=1`, and pinned DFlash2 ingest staging.
  - **`0014` Prefill (`+11%` @ 32K, `+20%` @ 256K, `+41.6%` @ 900K, `0` spills):** Single-pass 11-warp `fn_hcn_down_one2` (`144` regs, `-169 GB` DRAM @ 128K), BF16 Tensor-Core `fn_qsa_scores_hmma` (`108` regs, replacing scalar FMA QSA indexer), Blackwell native `e4m3x2` FP8 KV8 widening, async double-buffered PLE chunk pipeline (eliminating `warmAhead` chunk stalls), and `WORLD==1` zero-slice skip in `fn_hc_writeback_slices` (`-41 GB` DRAM @ 128K).
- **Default serving config:**
  - **1,048,576** tokens per stream (`CONTEXT=1048576`), **`PARALLEL=4`** concurrent streams (`13.64 GiB` each with `KV_DTYPE=fp8`, `54.56 GiB` total), **`PROMPT_CACHE_GIB=12`** (`~900k` cached FP8 tokens), **`TENSORFOLD_MEMORY_RESERVE_GIB=8`** (component estimate `37.64 + 54.56 + 12.0 = 104.20 GiB`, `112.20 GiB` incl. reserve on a `121.6 GiB` Spark; `KV_DTYPE=bf16` exact option supported with `PARALLEL=2`), **`BF16_NGRAM=1`** (zero-copy BF16 PLE `pread`), and DFlash2 drafting (`DRAFTS=1`, `DRAFTER=dflash2`).
  - SSD n-gram streaming: exports `TF_FLASHNEXT_PLE_IO=pread` and `TF_FLASHNEXT_WARM_AHEAD=1` by default so the BF16 PLE n-gram table streams directly from NVMe SSD without touching GPU VRAM or running an FP8 dequantization LUT.
  - Card sampling defaults: `TEMPERATURE=1.0`, `TOP_P=0.95`, `TOP_K=20`, `MAX_TOKENS=32768`.
  - Structured output (`response_format`) and required `tool_choice` via `libtfgrammar.so` (xgrammar `v0.2.8`, using `tokenizer-compat/tokenizer.json`).
- **One command:** `./start.sh` downloads the FP8 target, BF16 n-gram PLE shards, and DFlash2 draft checkpoint, builds the `sm_121` Docker image on the first run, verifies all SHA-256 hashes, and starts the server on port `8888`; `./stop.sh` stops it.

## Performance & Verification (Measured on NVIDIA DGX Spark)

Measured on a single DGX Spark (`121.6 GiB` unified memory, `CONTEXT=1048576`, `PARALLEL=4`, `KV_DTYPE=fp8`, `PROMPT_CACHE_GIB=12`, `DRAFTER=dflash2`, `BF16_NGRAM=1`, `v1.1.0` 14-patch build with zero-copy BF16 PLE `pread` and Blackwell `sm_121` patches `0013` + `0014`):

- **Startup & Memory Footprint:** Loaded in **`66.6 s`** (`DFlash2 weights loaded quant=nvfp4 layers=fp4 head=fp4 arena=434.6 MiB`). Engine reported **`model 37.64 GiB`** (**`-80 MiB`** vs `v1.0.0`'s `37.72 GiB`), `4` streams × `13.64 GiB` at `1,048,576` tokens (`fp8` caches), `70.9 GiB` left after an `8.0 GiB` reserve, and a **`12.0 GiB` prompt cache** (`min_avail_gib = 51.22 GiB` across the entire 6-stage suite vs `50.47 GiB` on `v1.0.0`, zero swap growth).
- **Quality & Agentic Benchmarks (live `1M` server, 4 concurrent streams — zero quality drift):**
  - `tool-eval-bench` `3.0.0` Hard Mode (`104` scenarios, `seed=42`, `parallel=4`): **`91/100` (`★★★★★ Excellent`, `190/208 pts`, exact match to `v1.0.0`)** in **`8m02s`** (`-40 s` / `+8.3%` faster than `v1.0.0`'s `8m42s`) — deployability **`74`** (`+1`), responsiveness **`34`** (`+3`), `1` safety warning (`TC-92`), `51,867` generated completion tokens (`604,950` in+out).
  - `sixcat-eval` `v0.9.0` (`challenge-v2`, `120` items, `--policy strict --thinking on --concurrency 4 --ctx 262144`): **`75.8%`** overall (**exact 6/6 category match to `v1.0.0`** — `math 90.0%`, `tools 85.0%`, `code 75.0%`, `knowledge 70.0%`, `instruct 70.0%`, `truth 65.0%`; `5` trunc vs `6`, `6` loops; `347,231` completion tokens) at **`37.2 tok/s`** suite throughput (`+7.5%` over `v1.0.0`'s `34.6 tok/s`, `-1m54s` wall).
  - `chronos-bench` `v0.2.0` (`chronos-rubric-2.3`, `--mode fast --concurrency 4 --weight-by-difficulty`, upgraded to **`77` primary tests** across `29` areas with `+10` new scenarios vs `v0.1.0`'s `62` tests): **`80/100` (`★★★★ Good`, `123/154 pts`, mean checkpoint `82.1%`, Pillar Macro `75.3/100`)** — **`19/29`** areas at **`100.0%`** (including 6 new `v0.2.0` areas: Temporal Calendar Scheduling, Ambiguity Clarification, Multi-File API Refactor, Semantic 3-Way Git Merge, Live SQLite Schema Migration, Multi-Tenant RBAC), `MECW = 65,536 tok`, `100.0%` abstention F1 (`0.0%` false refusal), `0.3%` parse failures, **`8,219 ms`** median turn latency (`-14.7%` vs `v1.0.0`'s `9,631 ms`), **`27.16 tok/s`** mean decode (**`+25.0%`** vs `21.73`), and **`11.43 s`** mean TTFT (**`-48.0%`** vs `21.99 s`).
- **Multi-Stream Decode, Cold Prefill & Batch Scaling (`v1.1.0` vs `v1.0.0`):**
  - `tools/bench_streams.py` (`1 / 2 / 4` streams, median of 3):
    - Prose decode: **`60.9 / 111.4 / 200.8 tok/s`** (**`+16.7% / +13.1% / +10.0%`** vs `v1.0.0`'s `52.2 / 98.5 / 182.6`).
    - Code decode: **`55.5 / 104.4 / 181.2 tok/s`** (**`+20.1% / +18.4% / +10.2%`** vs `v1.0.0`'s `46.2 / 88.2 / 164.5`).
    - Cold prefill (`4K / 8K / 16K / 32K / 64K`): **`4,086 / 4,480 / 4,555 / 4,669 / 4,641 tok/s`** (**`+2.8% / +7.3% / +8.8% / +11.1% / +12.1%`** vs `v1.0.0`).
  - `llm_context_benchmarks` (`0.5–256K` cold prefill, `--runs 2 --max-tokens 128 --batch-sizes 1,2,4`):
    - Prose: peak **`4,462.2 pp`** (`32k`), `4,430.7 pp` (`64k`), `4,343.3 pp / 47.4 tg` (`128k`, `+12.7%`), **`4,152.6 pp / 42.6 tg` (`256k`, `62.8 s` vs `75.4 s` prefill, `+20.2%`)**; batch `2048p/128g`: `B=1/2/4` **`46 / 65 / 86 tg`** (`431 s` vs `482 s`, `-10.6%` wall).
    - Code: peak **`4,358.8 pp`** (`8k`), `4,313.9 pp` (`64k`), `4,218.4 pp / 50.1 tg` (`128k`, `+11.5%`), **`4,065.4 pp / 53.6 tg` (`256k`, `61.1 s` vs `72.7 s` prefill, `+19.0%`)**; batch `2048p/128g`: `B=1/2/4` **`44 / 64 / 88 tg`** (`427 s` vs `473 s`, `-9.7%` wall).
- **Long-Context `1M` Needle Recall (`tools/needle.py`, `60%` depth — `-2m50s` total wall saved, `3/3 PASS`):**
  - `200k` (`199,741` tok): prefill **`47.31 s`** (`4,222 tok/s`, **`+15.7%`** vs `54.75 s`), total `47.6 s`, **`found yes`** (`'warm-library-4557'`).
  - `512k` (`511,404` tok): prefill **`137.56 s`** (`3,718 tok/s`, **`+28.8%`** vs `177.14 s`), total `138.1 s`, **`found yes`** (`'warm-library-4557'`).
  - `900k` (`898,972` tok): prefill **`293.26 s`** (`3,065 tok/s`, **`+41.6%` / `-121.9 s` saved** vs `415.20 s`), total `294.4 s`, **`found yes`** (`'warm-library-4557'`).
- **Prefix Caching, Tools & Exactness:**
  - `tools/prompt_reuse.py 30000 4 --other`: **PASS** — Turn 0 cold `31,568` tok (`7.04 s` vs `7.62 s`), Turns 1–4 with interleaved other conversation cached **`99.3%`** (`0.22–0.24 s` prefill).
  - `coder_audit.py`: **`TOOLS: PASS`** (single, parallel `['read_file', 'grep_search']`, multi-turn round-trip) and **`CACHE: HEALTHY`** (`99.3%–99.5%` warm hits, `0.0%` bust control).
  - DFlash2 speculative decoding & concurrent batch exactness (`tools/exact.py`, `tools/exact.py --pad 3k`): **PASS** (`463` / `510` drafts accepted, `6/6` baseline hashes identical across serial, `--no-drafts`, and 4-wide concurrent execution).
- **`v1.2.0` `786.7 MB` Chainguard `0`-CVE 6-Stage Verification (apples-to-apples vs `24.58 GB` `v1.1.0`):**
  - **100.00% token-for-token identical quality (`0` token diff across 13.9M+ tokens):** `tool-eval-bench 3.0.0` Hard **`91/100`** (`190/208 pts`, `51,867` ctok), `sixcat-eval v0.9.0` **`75.8%`** (`6/6` categories exact, `347,231` ctok), `chronos-bench v0.2.0` **`80/100`** (`123/154 pts`, `19/29` @ `100%`, `13,407,751` total tok), `1M` Needle **`3/3 PASS`** (`47.42 s` / `136.93 s` / `298.38 s`), `prompt_reuse` **PASS (`99.3%`)**, `coder_audit` **PASS (`3/3` tools, `99.3%–99.5%` cache)**, `exact.py` & `--pad 3k` **PASS (`6/6` bit-identical SHAs)**, and live `VISION=1` JPEG/WebP verified.
  - **Container & Telemetry:** **`786.7 MB`** (`505.9 MB` gzipped, **`31.2×` smaller**), **`7` packages** (vs `886`), **`0` CVEs** (down from `716`: `14C/119H`), zero shell, `65.0 s` boot (`37.64 GiB` model, `12.0 GiB` cache, `8` `.so` files mapped on host `libcuda.so.580.178.04`, `0 MiB` swap growth), `bench_streams` prose `60.1 / 109.4 / 197.1 tok/s`, code `54.6 / 102.6 / 178.3 tok/s`, `64K` prefill `4,641 tok/s` (`0.0%` delta), total 6-stage wall `7,600 s` vs `7,519 s` (`+1.08%`).

## Requirements

- An **NVIDIA DGX Spark** (or another GB10 system with 128 GB of unified memory, `aarch64`), with nothing else large in memory.
- Docker with the NVIDIA Container Toolkit, and your user in the `docker` group.
- ~2 GB free under Docker's root when pulling a prebuilt slim image (`PREBUILT_IMAGE`), or ~40 GB when building locally from source (`BUILD_LOCAL=1` / default when `PREBUILT_IMAGE` is unset), plus ~56.1 GiB (`60.2 GB`) for the FP8 checkpoint, ~38.4 GiB for the default BF16 n-gram PLE shards (omit with `BF16_NGRAM=0`), and ~0.8 GiB for the DFlash2 draft model.

## Quick start

```bash
git clone https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git
cd Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold
./start.sh
```

On the first run, `./start.sh` does five things:
1. Downloads `Qwen/Qwen4-35B-A3B-FP8` (`4d35041f`), the 128 unquantized BF16 `ngram_embedding` shards from `Qwen/Qwen4-35B-A3B` (`849378c8`, unless `BF16_NGRAM=0`), and `RadixArk/Qwen4-35B-A3B-Dflash2` (pinned revision), all resumable.
2. Builds `tensorfold-qwen4:main-3d0b1b5` with `patches/0001`–`0014` and kernels embedded for `sm_121`.
3. Verifies SHA-256 hashes for all 33 FP8 shards, all BF16 n-gram shards, metadata, `tiktoken.model`, `tokenizer-compat/tokenizer.json`, and the DFlash2 weights.
4. Launches `tensorfold-native serve` on port `8888`.
5. Runs a chat completion smoke test.

Override settings with environment variables or a `.env` file next to `start.sh`:

```bash
./start.sh restart                           # restart (validates args & capacity before stopping)
PRESET=512k ./start.sh restart               # 512K x 4 + 36 GiB prompt cache (best multi-session TTFT)
PRESET=1m-2x ./start.sh restart              # 1M x 2 + 36 GiB prompt cache (full 1M window, 1-2 sessions)
BF16_NGRAM=0 ./start.sh restart              # use bundled FP8 PLE (~56 GiB disk, skips BF16 ngram shards)
PARALLEL=2 KV_DTYPE=bf16 ./start.sh restart  # exact BF16 KV cache (~97 GiB at 1M window)
DRAFTS=0 ./start.sh restart                  # disable speculative drafting (--no-drafts)
./stop.sh                                    # stop the container
docker logs -f qwen4-35b-a3b-tf              # follow server logs
curl -s http://<spark-address>:8888/health
```

- `FOREGROUND=1 ./start.sh` stays attached.
- `DRY_RUN=1 ./start.sh` prints the `docker run` command without creating, stopping, or starting anything.
- Extra arguments pass straight to `tensorfold-native serve` (`./start.sh restart --context 262144`).

### Multi-session agent workloads (best concurrent TTFT)

The default `1M × 4` config (`PRESET=default`) statically reserves `4 × 13.64 GiB = 54.56 GiB` for the four `1M`-token lanes, which caps the remaining prompt cache at `~14–16 GiB` even if `PROMPT_CACHE_GIB` is raised. Because 30 of Qwen4's 40 layers are recurrent Gated DeltaNet layers, resuming after a small edit near the end of a `150K–440K` prompt requires rewinding to a recent saved checkpoint; under `2–3` concurrent long agent sessions, a `12 GiB` cache can evict intermediate checkpoints and trigger long cold re-prefills.

For multi-session coding agents where `512K` per session is plenty, use `PRESET=512k` (or put `PRESET=512k` in `.env`):

```bash
PRESET=512k ./start.sh restart
```

| Preset | `CONTEXT` | `PARALLEL` | `PROMPT_CACHE_GIB` | Static lane KV (`fp8`) | Best for |
| --- | ---: | ---: | ---: | ---: | --- |
| `default` | `1048576` | `4` | `12` | `54.56 GiB` (`13.64`/lane) | Full native `1M` window with 4 concurrent streams |
| `512k` | `524288` | `4` | `36` | `27.76 GiB` (`6.94`/lane) | **Multi-session coding agents** — frees `~27 GiB` so the full `36 GiB` checkpoint cache sticks (works with `VISION=1` too) |
| `1m-2x` | `1048576` | `2` | `36` | `27.28 GiB` (`13.64`/lane) | `1–2` concurrent sessions that still need the full `1M` window plus a `36 GiB` prompt cache |

Explicit `CONTEXT`, `PARALLEL`, or `PROMPT_CACHE_GIB` values still override the selected preset (for example, `PRESET=512k PROMPT_CACHE_GIB=32 ./start.sh restart`).

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment (`PARALLEL=2 ./start.sh restart`) or from `.env` (the environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `PRESET` | `default` | `default` (`1M × 4`, `12 GiB` cache), `512k` (`512K × 4`, `36 GiB` cache), or `1m-2x` (`1M × 2`, `36 GiB` cache); explicit `CONTEXT`/`PARALLEL`/`PROMPT_CACHE_GIB` win |
| `MODEL_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8` | FP8 checkpoint folder |
| `BF16_NGRAM` | `1` | `1`: stream unquantized BF16 n-gram PLE shards (default); `0`: bundled FP8 PLE |
| `BF16_NGRAM_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8-bf16ngram` | assembled BF16 n-gram overlay mounted at `/models/qwen4` when `BF16_NGRAM=1` |
| `DRAFTER_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-Dflash2` | DFlash2 folder, mounted read-only at `/models/draft` |
| `CONTEXT` | `1048576` | prompt + reply window per stream (up to `1048576`) |
| `PARALLEL` | `4` | concurrent request slots (`13.64 GiB` each at `1M` `fp8` KV) |
| `KV_DTYPE` | `fp8` | target KV cache: `fp8` or `bf16` (exact; use `PARALLEL=2` at `1M`) |
| `PROMPT_CACHE_GIB` | `12` | device prompt-cache cap in GiB (`~900k` FP8 tokens; `0` disables) |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | unified memory held in reserve for the OS |
| `DRAFTS` | `1` | `1`: draft with `DRAFTER`; `0`: `--no-drafts` |
| `DRAFTER` | `dflash2` | `dflash2`: the DFlash2 draft model (`--drafter /models/draft`) |
| `THINKING` | `1` | `1`: `--thinking`; `0`: `--no-thinking` |
| `THINKING_BUDGET` / `THINKING_RESERVE` | unset | optional reasoning token cap / visible-reply reserve |
| `LOOP_GUARD` / `TOOL_THINK_CLOSE` | `0` | optional `1`: enable `--loop-guard` / `--tool-think-close` |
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

- **3-layer Xet-friendly `786.7 MB` `0`-CVE runtime:** `scripts/prepare.sh` compiles `tensorfold-native` (with `sm_121` kernels embedded), `libtfgrammar.so`, and JPEG/WebP codecs inside the pinned `nvcr.io/nvidia/pytorch:26.07-py3` builder stage and packages only three runtime layers onto digest-pinned `cgr.dev/chainguard/glibc-dynamic` (zero shell, 7 packages, `0` CVEs vs `716` CVEs / `24.58 GB` baseline):
  1. Chainguard `glibc-dynamic` (`~10.28 MB`)
  2. Immutable CUDA Attachment-A layer (`~612 MB`: concrete `libcublasLt.so.13.6.0.2` + `libcublasLt.so.13` symlink + `/usr/share/doc/nvidia-cuda-eula/copyright` for `VISION=1`)
  3. Fast-changing app layer (`~164 MB`: `/opt/tensorfold/native` + `/opt/tensorfold/share`, omitting dead-weight `fatbin/`)
- **Using a prebuilt slim image:** Set `PREBUILT_IMAGE` to a digest-pinned image from `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold` (`~2 GB` disk needed; uses `hf containers pull` if available, else `docker pull`, and verifies `tf.patches` + `tf.kernels=embedded`):

```bash
PREBUILT_IMAGE="cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold@sha256:<digest>" ./start.sh
BUILD_LOCAL=1 ./start.sh   # force local multi-stage build
```

- **Publishing, SBOM & CVE gating (`scripts/publish-container.sh`):** Builds and verifies the 3-layer Chainguard image, generates SPDX + CycloneDX SBOMs (`syft v1.57.2`), enforces a zero High/Critical CVE gate (`grype v0.122.1 --fail-on high`), pushes Xet-compatible uncompressed OCI layers to `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold`, optionally signs and attests with keyless Cosign, and uploads SBOMs + digest to the GitHub Release:

```bash
DRY_RUN=1 ./scripts/publish-container.sh --tag v1.2.0
./scripts/publish-container.sh --tag v1.2.0
```

- **Deterministic CycloneDX 1.6 Recipe + AI-BOM (`tools/generate_aibom.py`):** Stdlib-only generator covering all pinned Hugging Face model shards (target FP8, BF16 n-gram PLE overlay, DFlash2), TensorFold + all `patches/*.patch` SHA-256 digests, build/runtime base images, `libcublasLt.so.13`, and `HF_CONTAINER_REPO`. Generated and attested automatically in `.github/workflows/release.yml`:

```bash
python3 tools/generate_aibom.py --deterministic -o dist/qwen4-spark-aibom.cdx.json
```

## Checks

Run the verification suite in `tools/` against the running server:

```bash
python3 tools/exact.py
python3 tools/exact.py --pad 3k
python3 tools/bench_streams.py http://127.0.0.1:8888
python3 tools/needle.py spark 200k
python3 tools/prompt_reuse.py 30000 4 --other
```
