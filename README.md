<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a> · adapted from <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a>'s DGX Spark TensorFold template</sub>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8</b> · 1M context · DFlash2 · patches <code>0001</code>–<code>0011</code></sub>
</p>

<p align="center">
  <img src="docs/benchmarks-12g.png" alt="DGX Spark Benchmarks — Qwen4-35B-A3B-FP8" width="760">
</p>

Serve **[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine (`tensorfold-native`, commit `3d0b1b50`) plus `patches/0001`–`0011` in NVIDIA's PyTorch container, with structured output and tool calling (`libtfgrammar.so`).

- **Model:** hybrid Gated DeltaNet + GQA mixture-of-experts (`qwen4_moe`).
  - 35B parameters total, 3B active, plus 20B n-gram embedding (PLE) and 2B MTP.
  - 40 layers: 30 `linear_attention` (GDN, 16 key heads × 128, 32 value heads × 128) and 10 `full_attention` (GQA, 16 query heads / 2 KV heads × 256, QSA block indexer budget 2,048).
  - Each layer routes a token to 8 of 256 experts (`moe_intermediate_size=512`), plus a shared expert (`512`).
  - Native context window: **1,048,576** tokens (`max_position_embeddings=1048576`).
  - Official FP8 checkpoint (`quant_method="fp8"`, `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`): 33 safetensors shards (`~56.07 GiB` / `60.2 GB` on disk; engine reports `37.72 GiB` loaded with FP8 PLE streamed from NVMe via `pread`).
- **Default drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), a DFlash2 block-diffusion draft model (5 causal GQA layers, `is_causal=true`, 0.40B parameters, `~0.74 GiB` BF16).
  - One pass drafts a block of 7 tokens (`block_size=8`: 1 anchor + 7 proposals) from target hidden states at layers `[19, 23, 27, 31, 35]` with a rank-256 top-16 candidate selector and a 2,048-token sliding window.
  - Patches `0004` + `0008` + `0010` + `0011` run it natively in the engine (`--drafter /models/draft`) with per-stream CUDA graph replay and `config.is_causal` attention masking. The target verifies every draft, so outputs match `--no-drafts`.
- **Default serving config:**
  - **1,048,576** tokens per stream (`CONTEXT=1048576`), **`PARALLEL=4`** concurrent streams (`13.64 GiB` each with `KV_DTYPE=fp8`, `54.56 GiB` total), **`PROMPT_CACHE_GIB=12`** (`~900k` cached FP8 tokens), **`TENSORFOLD_MEMORY_RESERVE_GIB=8`** (component estimate `37.72 + 54.56 + 12.0 = 104.28 GiB`, `112.28 GiB` incl. reserve on a `121.6 GiB` Spark; `KV_DTYPE=bf16` exact option supported with `PARALLEL=2`), and DFlash2 drafting (`DRAFTS=1`, `DRAFTER=dflash2`).
  - SSD n-gram streaming: exports `TF_FLASHNEXT_PLE_IO=pread` and `TF_FLASHNEXT_WARM_AHEAD=1` by default so the FP8 PLE n-gram table streams from NVMe SSD via positional `pread`.
  - Card sampling defaults: `TEMPERATURE=1.0`, `TOP_P=0.95`, `TOP_K=20`, `MAX_TOKENS=32768`.
  - Structured output (`response_format`) and required `tool_choice` via `libtfgrammar.so` (xgrammar `v0.2.8`, using `tokenizer-compat/tokenizer.json`).
- **One command:** `./start.sh` downloads the target and draft checkpoints, builds the `sm_121` Docker image on the first run, verifies all SHA-256 hashes, and starts the server on port `8888`; `./stop.sh` stops it.

## Performance & Verification (Measured on NVIDIA DGX Spark)

Measured on a single DGX Spark (`121.6 GiB` unified memory, `CONTEXT=1048576`, `PARALLEL=4`, `KV_DTYPE=fp8`, `DRAFTER=dflash2`, clean 11-patch `scripts/prepare.sh` build `tensorfold-qwen4:main-3d0b1b5`, `PATCHES_HASH=67153e79fef1`, binary `sha256:0d0e8ed5b7f7`):

- **Startup & Memory Footprint (Exact `8/8` Production Defaults):** Loaded in `63.7 s` (`start.sh` answered `/health` in `66 s`, smoke test `'OK'`, `2` tokens). Engine reported `model 37.72 GiB`, `4` streams × `13.64 GiB` at `1,048,576` tokens (`fp8` caches, `54.56 GiB`), `71.0 GiB` left after an `8.0 GiB` reserve, and an `8.0 GiB` prompt cache (`MemAvailable = 78 GiB` post-start; `min 66.38 GiB` and `0 MiB` swap across the 256K sweep).
- **Mirrored A/B Gain (`baseline-pre-r1` `34526d89` vs Clean 11-Patch `0d0e8ed5`, fixed `PROMPT_CACHE_GIB=8` / `8192 MiB`, `5 GiB` reserve, independent B/B noise block, 9/9 cells `AB: CONFIRMED_GAIN`):**
  - Distinct concurrent decode (`C=4` / `C=2`, aggregate `completion_tokens / wall_s`): `45.03 -> 112.06 tok/s` (**`+148.85%` / `2.49x`**) and `46.08 -> 71.69 tok/s` (**`+55.60%` / `1.56x`**).
  - Solo whole-request rates (`completion_tokens / wall_s`) & cold-decode rate (`completion_tokens / (wall_s - prefill_s)`): `cold_16k_decode` `81.35 -> 87.25 tok/s` (**`+7.26%`**), `solo_prose` `43.60 -> 46.17 tok/s` (**`+5.88%`**), `solo_code` `50.28 -> 52.48 tok/s` (**`+4.36%`**), `solo_seeded` (`seed=42`, `T=0.6`, 256 tok) `39.14 -> 40.73 tok/s` (**`+4.07%`**), `default_think_on` (`thinking=on`, `T=0`, 256 tok) `53.06 -> 54.70 tok/s` (**`+3.10%`**), `solo_math` `70.52 -> 71.74 tok/s` (**`+1.73%`**).
  - Cold 16K prefill (`12,759` tok, `15` cached): `4,484.6 -> 4,496.1 tok/s` (`+0.25%`).
- **Multi-Stream Decode & Cold Prefill (`tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2,4 --sizes 5000,10000,20000,40000,80000`):**
  - Wall-clock decode prose (`1 / 2 / 4` streams): **`46.9 / 89.6 / 166.8 tok/s`** total (up from `45.4 / 45.2 / 44.9 tok/s`, **`3.71x`** at 4 streams).
  - Wall-clock decode code (`1 / 2 / 4` streams): **`48.4 / 91.3 / 169.7 tok/s`** total (up from `46.3 / 46.6 / 46.6 tok/s`, **`3.64x`** at 4 streams).
  - Cold prefill (`3,963` / `7,889` / `15,763` / `31,459` / `62,852` tokens): **`4,490` / `4,581` / `4,541` / `4,485` / `4,387 tok/s`**.
  - Distinct-prompt concurrency (`concurrency_audit.py`): **`CONCURRENCY: VALID`** (`C=1/2/4`: `41.82 / 71.80 / 112.60 tok/s` aggregate, TTFT `p99=0.201 s`, 100% solo-vs-burst parity).
- **Exactness, Tools & Prefix Caching:**
  - `python3 tools/exact.py`: **PASS** — `6/6` drafted replies (`506` drafts accepted) match `"draft": false` and concurrent execution (`server max_batch_size 4, peak server running 4, client overlap 6`).
  - `python3 tools/exact.py --pad 3k`: **PASS** — `6/6` drafted replies (`489` drafts accepted) match `"draft": false` and concurrent execution (`peak server running 4, client overlap 6`).
  - Structured outputs: `tool_choice="required"` HTTP 200 (`get_weather({"city":"Tokyo"})`) and `response_format=json_schema` HTTP 200 (`{"x": 7, "ok": true}`).
  - Tool & prefix-cache audit (`coder_audit.py`): **`TOOLS: PASS`** (single, parallel `['read_file', 'grep_search']`, multi-turn round-trip) and **`CACHE: HEALTHY`** (`99.3%–99.5%` warm hits, `0.0%` bust control).
  - `tools/prompt_reuse.py 30000 4 --other`: **PASS** — Turn 0 cold `31,568` tokens (`7.27 s` prefill); Turns 1–4 with interleaved other conversation cached `99.2%–99.3%` (`0.22–0.23 s` prefill).
  - Fresh-vs-resumed short-suffix (`5` tok) DFlash2 parity and decisive needle-past-512 `ATTN_FUSED=1` vs `0` parity: both **PASS** (identical `token_sha`).
- **Long-Context Needle Retrieval (`tools/needle.py`, needle at 60% depth, one prompt at a time):**
  - `200k` (`199,741` prompt tokens): prefill `53.61 s`, total `54.0 s`, `found yes` (`'warm-library-4557'`).
  - `512k` (`511,404` prompt tokens): prefill `174.81 s`, total `175.4 s`, `found yes` (`'warm-library-4557'`).
  - `900k` (`898,972` prompt tokens): prefill `409.91 s`, total `411.0 s`, `found yes` (`'warm-library-4557'`).
- **Quality & Agentic Evaluation Benchmarks (live `1M` server):**
  - `tool-eval-bench` v3 Hard Mode (`104` scenarios, `seed=42`, `parallel=4`): **`90`** (`8m15s`, `2.52x` faster wall clock than pre-optimization `20m49s`).
  - `sixcat-eval` `v0.9.0` (`challenge-v2`, `120` items, `--policy strict --thinking on --concurrency 4 --ctx 262144`): **`71.7%`** overall (`knowledge 85%`, `math 85%`, `tools 85%`, `truth 65%`, `instruct 60%`, `code 50%`; prior `v0.5.1` `challenge-v1`: **`85.0%`**).
  - `chronos-bench` `v2.1` (unreleased 5-pillar local suite, `--mode fast --concurrency 4 --weight-by-difficulty`, `50` primary tests up to `256K`): **`63/100`** (`100%` completion, `9/16` areas at `100%` — Multi-File Python Bug-Hunt up to `128K`, Long-Doc Contract & Amendment Audit up to `256K`, Live DB & Code/SOP Rule Retention up to `128K`, Coupled Multi-Step Planning `D=4,8`, Tool Restraint, Dual-Control Rollback, Sharded Multi-Turn Sycophancy Pushback, and `0.000` pure context-length decay; `Tool Batching 1.52/turn`, `32.8%` parallel; prior `v1.5` `65K`: **`80/100`**).
  - `llm_context_benchmarks` (`0.5–256K` cold prefill, `--runs 2 --max-tokens 128 --batch-sizes 1,2,4`, exact `8/8` defaults, `66.38 GiB` min `MemAvailable`, `0 MiB` swap):
    - Prose: peak `4,283.0 pp` (`8k–16k`), `3,905.7 pp / 43.3 tg` (`128k`), **`3,489.2 pp / 43.3 tg` (`256k`, `77.6 s`)**; batch `2048p/128g`: `B=1/2/4` **`40.4 / 58.9 / 87.0 tg`** (`605.7 / 884.4 / 1,304.2 pp`).
    - Code: peak `4,116.9 pp` (`8k`), `3,772.5 pp / 43.8 tg` (`128k`), **`3,424.2 pp / 52.9 tg` (`256k`, `74.9 s`)**; batch `2048p/128g`: `B=1/2/4` **`40.6 / 59.3 / 85.2 tg`** (`608.6 / 888.6 / 1,277.7 pp`).

## Requirements

- An **NVIDIA DGX Spark** (or another GB10 system with 128 GB of unified memory, `aarch64`), with nothing else large in memory.
- Docker with the NVIDIA Container Toolkit, and your user in the `docker` group.
- ~40 GB free under Docker's root for the image, plus ~56.1 GiB (`60.2 GB`) for the checkpoint and ~0.8 GiB for the DFlash2 draft model.

## Quick start

```bash
git clone https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git
cd Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold
./start.sh
```

On the first run, `./start.sh` does five things:
1. Downloads `Qwen/Qwen4-35B-A3B-FP8` (`4d35041f`) and `RadixArk/Qwen4-35B-A3B-Dflash2` (pinned revision), both resumable.
2. Builds `tensorfold-qwen4:main-3d0b1b5` with `patches/0001`–`0011` and kernels embedded for `sm_121`.
3. Verifies SHA-256 hashes for all 33 target shards, metadata, `tiktoken.model`, `tokenizer-compat/tokenizer.json`, and the DFlash2 weights.
4. Launches `tensorfold-native serve` on port `8888`.
5. Runs a chat completion smoke test.

Override settings with environment variables or a `.env` file next to `start.sh`:

```bash
./start.sh restart                           # restart (validates args & capacity before stopping)
PARALLEL=2 KV_DTYPE=bf16 ./start.sh restart  # exact BF16 KV cache (~97 GiB at 1M window)
DRAFTS=0 ./start.sh restart                  # disable speculative drafting (--no-drafts)
./stop.sh                                    # stop the container
docker logs -f qwen4-35b-a3b-tf              # follow server logs
curl -s http://<spark-address>:8888/health
```

- `FOREGROUND=1 ./start.sh` stays attached.
- `DRY_RUN=1 ./start.sh` prints the `docker run` command without creating, stopping, or starting anything.
- Extra arguments pass straight to `tensorfold-native serve` (`./start.sh restart --context 262144`).

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment (`PARALLEL=2 ./start.sh restart`) or from `.env` (the environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8` | target checkpoint folder, mounted read-only at `/models/qwen4` |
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
