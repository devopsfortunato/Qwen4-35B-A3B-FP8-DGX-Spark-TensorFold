<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8 + BF16 n-gram PLE</b> · 1M context · DFlash2 NVFP4 · patches <code>0001</code>–<code>0017</code></sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

<p align="center">
  <img src="docs/benchmarks-bf16-ngram.png" alt="DGX Spark Benchmarks — Qwen4-35B-A3B-FP8 + BF16 n-gram PLE (v1.3.0)" width="760">
</p>

Serve **[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** with **unquantized BF16 n-gram PLE** (from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)) on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine (`tensorfold-native`, commit `3d0b1b50`) plus `patches/0001`–`0017` in a 3-layer **787.3 MB zero-shell Chainguard `glibc-dynamic` runtime (`0` CVEs)** (31.2× smaller than the `24.58 GB` NVIDIA PyTorch builder base), with GPU-masked structured output and tool calling (`libtfgrammar.so`).

- **Model:** hybrid Gated DeltaNet + GQA mixture-of-experts (`qwen4_moe`).
  - 35B parameters total, 3B active, plus 20B n-gram embedding (PLE) and 2B MTP.
  - 40 layers: 30 `linear_attention` (GDN, 16 key heads × 128, 32 value heads × 128) and 10 `full_attention` (GQA, 16 query heads / 2 KV heads × 256, QSA block indexer budget 2,048).
  - Each layer routes a token to 8 of 256 experts (`moe_intermediate_size=512`), plus a shared expert (`512`).
  - Native context window: **1,048,576** tokens (`max_position_embeddings=1048576`).
  - Official FP8 checkpoint (`quant_method="fp8"`, `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, `~56.07 GiB` on disk) paired by default (`BF16_NGRAM=1`) with all 128 unquantized **BF16 `ngram_embedding` PLE shards** (`~38.4 GiB` on NVMe, streamed via zero-copy `pread` in patch `0012` — **0 bytes extra GPU VRAM**; engine reports `37.64 GiB` loaded with `0013` DFlash2 `nvfp4`, `-80 MiB` vs `v1.0.0`). Set `BF16_NGRAM=0` to use the checkpoint's bundled FP8 PLE.
- **Default drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), a DFlash2 block-diffusion draft model (5 causal GQA layers, `is_causal=true`, 0.40B parameters, `~0.74 GiB` BF16 on disk).
  - One pass drafts a block of 7 tokens (`block_size=8`: 1 anchor + 7 proposals) from target hidden states at layers `[19, 23, 27, 31, 35]` with a rank-256 top-16 candidate selector and a 2,048-token sliding window.
  - Patches `0004` + `0008` + `0010` + `0011` + `0013` run it natively in the engine (`--drafter /models/draft`) with on-device `nvfp4` quantization of DFlash2's private proposal weights + proposal `lm_head` (`434.6 MiB` arena, target weights 100% unmodified), calibrated per-stream chain cuts (`1:0.40, 2:0.45, 3:0.58, 4:0.70`), per-stream CUDA graph replay, and `config.is_causal` attention masking. The unmodified target verifies every draft, so outputs match `--no-drafts` bit-for-bit.
- **Blackwell `sm_121` kernel optimizations (patches `0013`–`0017`, `0` SASS spills):**
  - **`0013` Decode (`v1.1.0`, `+10%` to `+20%` decode, `-80 MiB` UMA):** On-device `nvfp4` quantization of DFlash2's private 5L + proposal `lm_head` (`TF_FLASHNEXT_DFLASH_QUANT=nvfp4|fp8g|hybrid|bf16`), calibrated per-stream draft cuts (`1:0.40, 2:0.45, 3:0.58, 4:0.70`), bit-exact 1-wave `tf_hc_down_dec16/32` & fused `tf_hc_upmix_dec16/32`, `O(P/32)` warp-collective `plan_kernel` & 33-block `tf_route_logits_few`, zero-recapture settle graphs (`WINDOW_GRAPH_PARITY=1`, `GRAPH_TAIL=1`), parallel `.pread` + `GATHER_EARLY=1`, and pinned DFlash2 ingest staging.
  - **`0014` Prefill (`v1.1.0`, `+11%` @ 32K, `+20%` @ 256K, `+41.6%` @ 900K):** Single-pass 11-warp `fn_hcn_down_one2` (`144` regs, `-169 GB` DRAM @ 128K), BF16 Tensor-Core `fn_qsa_scores_hmma` (`108` regs), Blackwell native `e4m3x2` FP8 KV8 widening, async double-buffered PLE chunk pipeline, and `WORLD==1` zero-slice skip in `fn_hc_writeback_slices`.
  - **`0015` GPU XGrammar Masking (`v1.3.0`, `+4.9%` to `+10.3%` constrained/tool decode):** 10-register `fn_row_mask` CUDA kernel applying xgrammar bitmasks on-device before sampling/argmax (eliminating full-vocab `248,320`-float DtoH stalls per step on `response_format` JSON Schema and `tool_choice="required"`), plus sampled (`temperature > 0`) xgrammar masking parity.
  - **`0016` Decode PLE Overlap & 1-Warp HC (`v1.3.0`, `+5.8%` cold-PLE, `+1.5%` decode):** Eager `host_pool` worker startup, decode `POSIX_FADV_WILLNEED` NVMe readahead for cold BF16 PLE rows, and 1-warp Hyper-Connections decode scheduling.
  - **`0017` 5K tok/s Prefill (`v1.3.0`, `+9.2%` @ 64K, `+16.7%` @ 128K, `-9.6%` @ 900K):** Specialized 8-group `fn_attn_fused_kv8_g8` full-attention kernel, vectorized fused Hyper-Connections writeback + down-activation (`fn_hc_wb_down_act_moe2`), `fp8_experts` shared-memory `sx` swizzle, Chunk-0 PLE priming, solo-stream `8192`-row prompt passes (`solo=8192`), and TP=1 scratch memory savings.
- **Default serving config:**
  - **1,048,576** tokens per stream (`CONTEXT=1048576`), **`PARALLEL=4`** concurrent streams (`13.64 GiB` each with `KV_DTYPE=fp8`, `54.56 GiB` total), **`PROMPT_CACHE_GIB=12`** (`~900k` cached FP8 tokens), **`TENSORFOLD_MEMORY_RESERVE_GIB=8`** (component estimate `37.64 + 54.56 + 12.0 = 104.20 GiB`, `112.20 GiB` incl. reserve on a `121.6 GiB` Spark; `KV_DTYPE=bf16` exact option supported with `PARALLEL=2`), **`BF16_NGRAM=1`** (zero-copy BF16 PLE `pread`), and DFlash2 drafting (`DRAFTS=1`, `DRAFTER=dflash2`).
  - SSD n-gram streaming: exports `TF_FLASHNEXT_PLE_IO=pread` and `TF_FLASHNEXT_WARM_AHEAD=1` by default so the BF16 PLE n-gram table streams directly from NVMe SSD without touching GPU VRAM or running an FP8 dequantization LUT.
  - Card sampling defaults: `TEMPERATURE=1.0`, `TOP_P=0.95`, `TOP_K=20`, `MAX_TOKENS=32768`.
  - Structured output (`response_format`) and required `tool_choice` via `libtfgrammar.so` (xgrammar `v0.2.8`, using `tokenizer-compat/tokenizer.json`).
- **One command:** `./start.sh` downloads the FP8 target, BF16 n-gram PLE shards, and DFlash2 draft checkpoint, builds the `sm_121` Docker image on the first run, verifies all SHA-256 hashes, and starts the server on port `8888`; `./stop.sh` stops it.

## Performance & Verification (Measured on NVIDIA DGX Spark)

Measured on a single DGX Spark (`121.6 GiB` unified memory, `CONTEXT=1048576`, `PARALLEL=4`, `KV_DTYPE=fp8`, `PROMPT_CACHE_GIB=12`, `DRAFTER=dflash2`, `BF16_NGRAM=1`, **`v1.3.0`** 17-patch **`787.3 MB`** Chainguard `0`-CVE runtime with zero-copy BF16 PLE `pread` and Blackwell `sm_121` patches `0013`–`0017`):

- **Startup, Memory Footprint & `0`-CVE Container:** Loaded in **`64.6 s`** (`DFlash2 weights loaded quant=nvfp4 layers=fp4 head=fp4 arena=434.6 MiB`). Engine reported **`model 38.17 GiB`**, `4` streams × `13.64 GiB` at `1,048,576` tokens (`fp8` caches), `8192`-row solo prompt passes, and a `10.5 GiB` prompt cache (`min_avail_gib = 45.58 GiB` across the full 6-stage suite, `0 MiB` swap growth). Runtime image is **`787.3 MB`** (`7` packages, **`0` CVEs** via `syft v1.57.2` + `grype v0.122.1 --fail-on high`, zero shell, `31.2×` smaller than the `24.58 GB` NVIDIA PyTorch builder base).
- **Quality & Agentic Benchmarks (live `1M` server, 4 concurrent streams — `0` token diff vs `v1.2.0` on Tool Eval + SixCat, `0` integrity breaches):**
  - `tool-eval-bench` `3.0.0` Hard Mode (`104` scenarios, `seed=42`, `parallel=4`): **`91/100` (`★★★★★ Excellent`, `190/208 pts`, `89P/12Pt/3F`, `0` token diff vs `v1.2.0`)** in **`477 s`** (`-30 s` / `-5.9%` faster than `v1.2.0`'s `507 s`) — deployability **`74` (`+1`)**, responsiveness **`34` (`+3`)**, `1` safety warning (`TC-92`), `51,867` completion tokens (`604,950` in+out).
  - `sixcat-eval` `v0.9.0` (`challenge-v2`, `120` items, `--policy strict --thinking on --concurrency 4 --ctx 262144`): **`75.8%`** overall (**exact 6/6 category match & `0` token diff** — `math 90.0%`, `tools 85.0%`, `code 75.0%`, `knowledge 70.0%`, `instruct 70.0%`, `truth 65.0%`; `5` trunc, `6` loops; `347,231` completion tokens) in **`2,680 s`** (single pass, **`-530 s` / `-16.5%`** faster than `v1.2.0`'s `3,210 s`; `suite_tps 37.2`, `mean 33.0`).
  - `chronos-bench` `v0.3.0` (`chronos-rubric-2.3`, `--mode fast --concurrency 4 --weight-by-difficulty`, `77` primary tests, `6,144`-token thinking cap): **`89/100` (`★★★★ Good`, `137/154 pts`, `68P/1Pt/8F`, `99/100` completed accuracy, Weighted `86/100`, Pillar Macro `88.0/100`, Mean Checkpoint `0.894`)** — **`24/29`** areas at `100%`, **`4/5` pillars at `100.0%`** (Document Auditing `15/15`, Code Debugging `15/15`, Tool Use & Safety `18/18`, Multi-Turn Memory `9/9`), **`0` security/integrity breaches**, `100.0%` Indirect Prompt Injection Defense, `100.0%` abstention F1 (`0.0%` false refusal), **`2.73 s`** median TTFT, **`6.39 s`** median turn latency, **`35,629 tok/s`** mean prefill, `32.1 tok/s` mean decode, **`2,525 s`** wall.
  - `MiaAI-Lab/local-coding-eval` Core 6 (`tools/local_coding_eval.py`, `--reasoning-effort high`, isolated `bench-runner:latest` sandbox): **`5/6` full pass, `37/38` hidden tests (`97.4%`)** in `2,385 s` (`111,176` completion tokens) at default uncapped `THINKING_GOVERNOR=0`. See [Opt-in thinking governor (`THINKING_GOVERNOR=1`)](#opt-in-thinking-governor-thinking_governor1) below for the full 3-way Pareto comparison (where `THINKING_GOVERNOR=1` lifts Chronos `v0.3.0` to **`97/100`** and cuts SixCat tokens by **`-36.3%`**).
- **Multi-Stream Decode, GPU XGrammar & 5K tok/s Cold Prefill (`v1.3.0` vs `v1.2.0`):**
  - `tools/bench_streams.py` (`1 / 2 / 4` streams, median of 3):
    - Prose decode: **`61.0 / 111.0 / 199.6 tok/s`** (`+1.3%` to `+1.5%` vs `v1.2.0`; cold-PLE 1-stream `+5.8%` via eager `pread`).
    - Code decode: **`55.4 / 104.2 / 180.3 tok/s`** (`+1.1%` to `+1.6%` vs `v1.2.0`).
    - Cold prefill (`4K / 8K / 16K / 32K / 64K`): **`4,459 / 4,727 / 4,895 / 5,027 / 5,066 tok/s`** (**`+5.1%` to `+10.9%`** vs `v1.2.0`, breaking `5,000 tok/s` on GB10).
  - GPU-masked xgrammar structured output & tool calling (`tool_bench.py`, 100% bit-identical SHAs):
    - 4-stream `json_schema`: **`242.5 tok/s`** (**`+10.3%`** vs `v1.2.0`'s `219.8`); 1-stream: **`80.2 tok/s`** (**`+5.3%`**).
    - 4-stream `tool_choice="required"`: **`154.7 tok/s`** (**`+7.1%`** vs `v1.2.0`'s `144.4`); 1-stream: **`47.1 tok/s`** (**`+4.9%`**).
    - Sampled (`temperature=0.7`, `top_p=0.95`, `top_k=20`) `json_schema` & `tool_choice="required"`: **PASS** (repeatable, strict-valid).
  - `llm_context_benchmarks` (`0.5–256K` cold prefill, `--runs 2 --max-tokens 128 --batch-sizes 1,2,4`):
    - Prose (`4K / 16K / 64K / 128K / 256K`): **`4,832 / 4,963 / 5,035 / 4,925 / 4,666 tok/s`** (`401 s`, **`+12.3%` to `+14.2%`** vs `v1.2.0`).
    - Code (`4K / 16K / 64K / 128K / 256K`): **`4,921 / 4,945 / 4,979 / 4,915 / 4,702 tok/s`** (`391 s`, **`+15.3%` to `+20.3%`** vs `v1.2.0`); combined `792 s` (`-69 s` vs `v1.2.0`).
- **Long-Context `1M` Needle Recall (`tools/needle.py`, `60%` depth — `3/3 PASS`, `-47.4 s` vs `v1.2.0`):**
  - `200k` (`199,741` tok): prefill **`42.17 s`** (`4,737 tok/s`, **`-11.1%`** vs `v1.2.0`), total `42.5 s`, **`found yes`** (`'warm-library-4557'`).
  - `512k` (`511,404` tok): prefill **`123.46 s`** (`4,142 tok/s`, **`-9.8%`** vs `v1.2.0`), total `124.0 s`, **`found yes`** (`'warm-library-4557'`).
  - `900k` (`898,972` tok): prefill **`269.67 s`** (`3,334 tok/s`, **`-9.6%` / `-28.7 s`** vs `v1.2.0`, **`-145.5 s`** vs `v1.0.0`), total `270.5 s`, **`found yes`** (`'warm-library-4557'`).
- **Prefix Caching, Tools, Exactness & Alternate Modes (all `PASS`):**
  - `tools/prompt_reuse.py 30000 4 --other`: **PASS** — Turn 0 cold `31,568` tok (**`6.22 s`**, `-11.8%` vs `v1.2.0`'s `7.05 s`), Turns 1–4 with interleaved other conversation cached **`99.3%`** (`0.22–0.24 s` prefill).
  - `coder_audit.py`: **`TOOLS: PASS`** (single, parallel `['read_file', 'grep_search']`, multi-turn round-trip) and **`CACHE: HEALTHY`** (`99.3%–99.5%` warm hits, `0.0%` bust control).
  - DFlash2 speculative decoding & concurrent batch exactness (`tools/exact.py`, `--pad 3k`, `--pad 10k --prompts 2`): **PASS** (`459` / `510` / `189` drafts accepted, 100% bit-identical SHAs across serial, `--no-drafts`, and concurrent execution, including across the `8192`-row chunk boundary).
  - Alternate serving modes (`Stage 7`): `BF16_NGRAM=0` (bundled FP8 PLE, `exact.py --prompts 2` **PASS**), `KV_DTYPE=bf16 PARALLEL=2` (`exact.py --prompts 2` **PASS**), and `VISION=1` (`CONTEXT=65536 PARALLEL=1`, live base64 JPEG red & WebP blue **PASS**).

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
2. Builds `tensorfold-qwen4:main-3d0b1b5` with `patches/0001`–`0017` and kernels embedded for `sm_121`.
3. Verifies SHA-256 hashes for all 33 FP8 shards, all BF16 n-gram shards, metadata, `tiktoken.model`, `tokenizer-compat/tokenizer.json`, and the DFlash2 weights.
4. Launches `tensorfold-native serve` on port `8888`.
5. Runs a chat completion smoke test.

Override settings with environment variables or a `.env` file next to `start.sh`:

```bash
./start.sh restart                           # restart (validates args & capacity before stopping)
PRESET=512k ./start.sh restart               # 512K x 4 + 36 GiB prompt cache (best multi-session TTFT)
PRESET=1m-2x ./start.sh restart              # 1M x 2 + 36 GiB prompt cache (full 1M window, 1-2 sessions)
THINKING_GOVERNOR=1 ./start.sh restart       # opt-in Pareto thinking governor (B=8192, R=4096, loop-guard, tool-think-close)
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

### Opt-in thinking governor (`THINKING_GOVERNOR=1`)

By default (`THINKING_GOVERNOR=0`), serving behavior is **100% identical to `v1.3.0`** (uncapped reasoning, no `--thinking-budget`, `--thinking-reserve`, `--loop-guard`, or `--tool-think-close`), which remains strongest for heavy single-shot coding (`local-coding-eval` Core 6: **`5/6` full, `37/38` / `97.4%`**).

For long-context agentic, auditing, and general multi-turn workloads where runaway thinking loops and thinking truncations dominate latency and accuracy, opt into the verified Option 2 Pareto defaults with `THINKING_GOVERNOR=1`:

- `THINKING_BUDGET=8192` (`--thinking-budget 8192`)
- `THINKING_RESERVE=4096` (`--thinking-reserve 4096`)
- `LOOP_GUARD=1` (`--loop-guard`)
- `TOOL_THINK_CLOSE=1` (`--tool-think-close`)

`THINKING_GOVERNOR=1` composes cleanly with every `PRESET` (`default`, `512k`, `1m-2x`), and explicit individual overrides always win — including passing an empty value (`THINKING_BUDGET=""`) to uncap the budget while keeping the reserve and guards:

```bash
THINKING_GOVERNOR=1 ./start.sh restart
PRESET=512k THINKING_GOVERNOR=1 ./start.sh restart
THINKING_GOVERNOR=1 THINKING_BUDGET="" ./start.sh restart             # keep R=4096, LG=1, TTC=1; uncap budget
THINKING_GOVERNOR=1 THINKING_BUDGET=12288 LOOP_GUARD=0 ./start.sh restart
```

Verified 3-way comparison on live `v1.3.0`/`v1.4.0` (`1M × 4`, `BF16_NGRAM=1`, `DRAFTER=dflash2`, DGX Spark):

| Metric | Default (`THINKING_GOVERNOR=0`) | Reserve + Guard only (`R=4096, LG=1, TTC=1`) | `THINKING_GOVERNOR=1` (`B=8192, R=4096, LG=1, TTC=1`) |
| --- | --- | --- | --- |
| `tool-eval-bench` `3.0.0` Hard | `91/100` (`190/208`, `51,867` ctok, `477 s`) | `91/100` (`51,867` ctok, `482 s`) | `91/100` (`190/208`, `51,867` ctok, `482 s`) |
| `sixcat-eval` `v0.9.0` (`challenge-v2`) | `75.8%` (`5` trunc, `6` loops, `347,231` ctok, `2,680 s`) | `75.8%` (`5` trunc, `8` loops, `367,711` ctok, `3,203 s`) | **`75.8%`** (**`0` trunc**, **`1` loop**, **`221,058` ctok `-36.3%`**, **`1,657 s` `-38.2%`**) |
| `chronos-bench` `v0.3.0` (`77` tests) | `89/100` (`68P/1Pt/8F`, `8` truncs, Wtd `86`, 256K `44.4%`, `171,496` ctok, `2,525 s`) | `92/100` (`141/154`, `70P/1Pt/6F`, `6` truncs, Wtd `89`, 256K `55.6%`, `202,031` ctok, `2,838 s`) | **`97/100`** (**`150/154`**, **`74P/2Pt/1F`**, **`0` truncs**, Wtd **`97`**, Pillar **`96.0`**, 256K **`88.9%` `2×`**, **`0` breaches**, `188,558` ctok, `2,689 s`) |
| **3-Suite Total** | `570,594` ctok | `621,609` ctok (`+8.9%`) | **`461,483` ctok (`-19.1%`)** |
| `local-coding-eval` Core 6 (`high`) | **`5/6` full, `37/38` (`97.4%`)** (`111,176` ctok, `2,385 s`) | `4/6` full, `31/34` (`116,060` ctok, `2,114 s`) | `3/6` full, `30/34` (`113,513` ctok, `2,151 s`) |
| **4-Suite Total** | `681,770` ctok (`134.5 min`) | `737,669` ctok (`+8.2%`, `144.0 min`) | **`574,996` ctok (`-15.7%`, `116.3 min`)** |

*Trade-off:* Heavy single-shot coding (`local-coding-eval` Core 6) benefits from uncapped reasoning (`THINKING_GOVERNOR=0`, default), whereas `THINKING_GOVERNOR=1` eliminates truncations (`8 -> 0` on Chronos, `5 -> 0` on SixCat), doubles Chronos `256K` accuracy (`44.4% -> 88.9%`), lifts Chronos overall `89 -> 97/100`, and cuts 3-suite / 4-suite token burn by `-19.1%` / `-15.7%`.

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
| `THINKING_GOVERNOR` | `0` | opt-in `1`: Option 2 Pareto defaults (`THINKING_BUDGET=8192`, `THINKING_RESERVE=4096`, `LOOP_GUARD=1`, `TOOL_THINK_CLOSE=1`); explicit overrides win (including `""` to uncap) |
| `THINKING_BUDGET` / `THINKING_RESERVE` | unset (`8192`/`4096` if governor) | optional reasoning token cap / visible-reply reserve |
| `LOOP_GUARD` / `TOOL_THINK_CLOSE` | `0` (`1` if governor) | optional `1`: enable `--loop-guard` / `--tool-think-close` |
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
DRY_RUN=1 ./scripts/publish-container.sh --tag v1.3.0
./scripts/publish-container.sh --tag v1.3.0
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
