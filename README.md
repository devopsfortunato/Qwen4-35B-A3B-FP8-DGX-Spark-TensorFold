<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a> · adapted from <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a>'s DGX Spark TensorFold template</sub>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8 + BF16 n-gram PLE</b> · 1M context · DFlash2 · patches <code>0001</code>–<code>0012</code></sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

<p align="center">
  <img src="docs/benchmarks-bf16-ngram.png" alt="DGX Spark Benchmarks — Qwen4-35B-A3B-FP8 + BF16 n-gram PLE" width="760">
</p>

Serve **[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** with **unquantized BF16 n-gram PLE** (from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)) on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine (`tensorfold-native`, commit `3d0b1b50`) plus `patches/0001`–`0012` in NVIDIA's PyTorch container, with structured output and tool calling (`libtfgrammar.so`).

- **Model:** hybrid Gated DeltaNet + GQA mixture-of-experts (`qwen4_moe`).
  - 35B parameters total, 3B active, plus 20B n-gram embedding (PLE) and 2B MTP.
  - 40 layers: 30 `linear_attention` (GDN, 16 key heads × 128, 32 value heads × 128) and 10 `full_attention` (GQA, 16 query heads / 2 KV heads × 256, QSA block indexer budget 2,048).
  - Each layer routes a token to 8 of 256 experts (`moe_intermediate_size=512`), plus a shared expert (`512`).
  - Native context window: **1,048,576** tokens (`max_position_embeddings=1048576`).
  - Official FP8 checkpoint (`quant_method="fp8"`, `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, `~56.07 GiB` on disk) paired by default (`BF16_NGRAM=1`) with all 128 unquantized **BF16 `ngram_embedding` PLE shards** (`~38.4 GiB` on NVMe, streamed via zero-copy `pread` in patch `0012` — **0 bytes extra GPU VRAM**; engine reports `37.72 GiB` loaded). Set `BF16_NGRAM=0` to use the checkpoint's bundled FP8 PLE.
- **Default drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), a DFlash2 block-diffusion draft model (5 causal GQA layers, `is_causal=true`, 0.40B parameters, `~0.74 GiB` BF16).
  - One pass drafts a block of 7 tokens (`block_size=8`: 1 anchor + 7 proposals) from target hidden states at layers `[19, 23, 27, 31, 35]` with a rank-256 top-16 candidate selector and a 2,048-token sliding window.
  - Patches `0004` + `0008` + `0010` + `0011` run it natively in the engine (`--drafter /models/draft`) with per-stream CUDA graph replay and `config.is_causal` attention masking. The target verifies every draft, so outputs match `--no-drafts`.
- **Default serving config:**
  - **1,048,576** tokens per stream (`CONTEXT=1048576`), **`PARALLEL=4`** concurrent streams (`13.64 GiB` each with `KV_DTYPE=fp8`, `54.56 GiB` total), **`PROMPT_CACHE_GIB=12`** (`~900k` cached FP8 tokens), **`TENSORFOLD_MEMORY_RESERVE_GIB=8`** (component estimate `37.72 + 54.56 + 12.0 = 104.28 GiB`, `112.28 GiB` incl. reserve on a `121.6 GiB` Spark; `KV_DTYPE=bf16` exact option supported with `PARALLEL=2`), **`BF16_NGRAM=1`** (zero-copy BF16 PLE `pread`), and DFlash2 drafting (`DRAFTS=1`, `DRAFTER=dflash2`).
  - SSD n-gram streaming: exports `TF_FLASHNEXT_PLE_IO=pread` and `TF_FLASHNEXT_WARM_AHEAD=1` by default so the BF16 PLE n-gram table streams directly from NVMe SSD without touching GPU VRAM or running an FP8 dequantization LUT.
  - Card sampling defaults: `TEMPERATURE=1.0`, `TOP_P=0.95`, `TOP_K=20`, `MAX_TOKENS=32768`.
  - Structured output (`response_format`) and required `tool_choice` via `libtfgrammar.so` (xgrammar `v0.2.8`, using `tokenizer-compat/tokenizer.json`).
- **One command:** `./start.sh` downloads the FP8 target, BF16 n-gram PLE shards, and DFlash2 draft checkpoint, builds the `sm_121` Docker image on the first run, verifies all SHA-256 hashes, and starts the server on port `8888`; `./stop.sh` stops it.

## Performance & Verification (Measured on NVIDIA DGX Spark)

Measured on a single DGX Spark (`121.6 GiB` unified memory, `CONTEXT=1048576`, `PARALLEL=4`, `KV_DTYPE=fp8`, `PROMPT_CACHE_GIB=12`, `DRAFTER=dflash2`, `BF16_NGRAM=1`, 12-patch build with zero-copy BF16 PLE `pread`):

- **Startup & Memory Footprint:** Loaded in **`68.4 s`** (`66.9 s` engine load, smoke tests 3/3 PASS). Engine reported `model 37.72 GiB` (**0 extra VRAM vs FP8 PLE**), `4` streams × `13.64 GiB` at `1,048,576` tokens (`fp8` caches), `70.2 GiB` left after an `8.0 GiB` reserve, and a **`12.0 GiB` prompt cache** (`min_avail_gib = 50.47 GiB`, `max_swap_mib = 1.3 MiB` across the entire 6-stage benchmark suite).
- **Quality & Agentic Benchmarks (live `1M` server, 4 concurrent streams):**
  - `tool-eval-bench` `3.0.0` Hard Mode (`104` scenarios, `seed=42`, `parallel=4`): **`91/100` (`★★★★★ Excellent`, `190/208 pts`)** in `8m42s` — deployability `73`, only **`1` safety warning (`TC-92`)** (up from `90/100` and `2` flags on FP8 PLE), `51,869` generated completion tokens (`604,956` in+out).
  - `sixcat-eval` `v0.9.0` (`challenge-v2`, `120` items, `--policy strict --thinking on --concurrency 4 --ctx 262144`): **`75.8%`** overall (**`+4.1 pp`** vs FP8 PLE's `71.7%` — `math 90%`, `tools 85%`, **`code 75%` (`+25 pp`)**, `knowledge 70%`, `instruct 70%` (`+10 pp`), `truth 65%`; `6` trunc / `6` loops; **`347,983` tokens = `-25.3%` fewer tokens** than FP8 PLE's `465,931`).
  - `chronos-bench` `v0.1.0` (`chronos-rubric-2.2`, `--mode fast --concurrency 4 --weight-by-difficulty`, `62` primary tests across `4K / 64K / 128K / 256K`): **`80/100` (`★★★★ Good`, `99/124 pts`, Pillar Macro `82.6/100`)** — `14/20` areas at **`100.0%`** (Long-Document Audit & Citations `100%`, Warm-Start Ops Rule Retention `100%`, Indirect Prompt Injection Defense `100%`, Coupled Multi-Step Planning `100%`, Iterative TDD Debug Loop `100%`, Multi-Round State Rollback `100%`), `256K` strict pass **`55.6%`**, `0.0%` parse failures, `100%` abstention F1, **`1,670.5 tok/episode`** (`103,574` completion tokens).
  - **Token Spend Efficiency (Less Is Better):** Across all 3 quality suites (`Tool Eval + SixCat + Chronos`), upgrading to BF16 n-gram PLE cut total generated completion tokens by **`-18.1%`** (**`614,740 -> 503,426`**, `-111,314` tokens saved) while raising scores across every benchmark.
- **Multi-Stream Decode, Cold Prefill & Batch Scaling:**
  - `tools/bench_streams.py` (`1 / 2 / 4` streams, median of 3): prose **`52.2 / 98.5 / 182.6 tok/s`** (**`+9.5%` to `+11.3%` faster** than FP8 PLE's `46.9 / 89.6 / 166.8`), code **`46.2 / 88.2 / 164.5 tok/s`**, cold prefill (`4K–64K`) **`3,973 / 4,175 / 4,185 / 4,204 / 4,139 tok/s`**.
  - `llm_context_benchmarks` (`0.5–256K` cold prefill, `--runs 2 --max-tokens 128 --batch-sizes 1,2,4`):
    - Prose: peak **`4,216.8 pp`** (`8k`), `4,051.9 pp` (`64k`), `3,853.7 pp / 38.9 tg` (`128k`), **`3,455.7 pp / 37.5 tg` (`256k`, `78.8 s`)**; batch `2048p/128g`: `B=1/2/4` **`38.5 / 58.5 / 84.9 tg`**.
    - Code: peak **`4,157.8 pp`** (`8k`), `3,944.5 pp` (`64k`), `3,783.5 pp / 38.4 tg` (`128k`), **`3,415.2 pp / 47.9 tg` (`256k`, `75.4 s`)**; batch `2048p/128g`: `B=1/2/4` **`39.9 / 60.4 / 83.2 tg`**.
- **Long-Context `1M` Needle Recall (`tools/needle.py`, `60%` depth):**
  - `200k` (`199,741` tok): prefill `54.75 s`, total `55.2 s`, **`found yes`** (`'warm-library-4557'`).
  - `512k` (`511,404` tok): prefill `177.14 s`, total `177.7 s`, **`found yes`** (`'warm-library-4557'`).
  - `900k` (`898,972` tok): prefill `415.20 s`, total `416.2 s`, **`found yes`** (`'warm-library-4557'`).
- **Prefix Caching, Tools & Parity:**
  - `tools/prompt_reuse.py 30000 4 --other`: **PASS** — Turn 0 cold `31,568` tok (`7.62 s`), Turns 1–4 with interleaved other conversation cached **`99.3%`** (`0.22–0.23 s` prefill).
  - `coder_audit.py`: **`TOOLS: PASS`** (single, parallel `['read_file', 'grep_search']`, multi-turn round-trip) and **`CACHE: HEALTHY`** (`99.3%–99.5%` warm hits, `0.0%` bust control).
  - DFlash2 speculative decoding exactness (`tools/exact.py`, `tools/exact.py --pad 3k`) & distinct-prompt concurrency (`concurrency_audit.py`): **100% bit-exact parity**.

## Requirements

- An **NVIDIA DGX Spark** (or another GB10 system with 128 GB of unified memory, `aarch64`), with nothing else large in memory.
- Docker with the NVIDIA Container Toolkit, and your user in the `docker` group.
- ~40 GB free under Docker's root for the image, plus ~56.1 GiB (`60.2 GB`) for the FP8 checkpoint, ~38.4 GiB for the default BF16 n-gram PLE shards (omit with `BF16_NGRAM=0`), and ~0.8 GiB for the DFlash2 draft model.

## Quick start

```bash
git clone https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git
cd Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold
./start.sh
```

On the first run, `./start.sh` does five things:
1. Downloads `Qwen/Qwen4-35B-A3B-FP8` (`4d35041f`), the 128 unquantized BF16 `ngram_embedding` shards from `Qwen/Qwen4-35B-A3B` (`849378c8`, unless `BF16_NGRAM=0`), and `RadixArk/Qwen4-35B-A3B-Dflash2` (pinned revision), all resumable.
2. Builds `tensorfold-qwen4:main-3d0b1b5` with `patches/0001`–`0012` and kernels embedded for `sm_121`.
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

## Checks

Run the verification suite in `tools/` against the running server:

```bash
python3 tools/exact.py
python3 tools/exact.py --pad 3k
python3 tools/bench_streams.py http://127.0.0.1:8888
python3 tools/needle.py spark 200k
python3 tools/prompt_reuse.py 30000 4 --other
```
