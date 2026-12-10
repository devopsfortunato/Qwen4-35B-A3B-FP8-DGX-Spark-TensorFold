# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

## [1.5.0] - 2026-12-10

### Added & Changed

- **`Qwen/Qwen4-35B-A3B-FP8` `1207` Embedded MTP Default (`DRAFTER=mtp`, `96ea0a8503ca`):**
  - Updated `MODEL_REV` to `96ea0a8503cae69ab63ba4710bce595e50d2998e` and updated pinned SHA-256 digests in `TARGET_SHA256_MANIFEST` for the updated MTP shards (`model-00031..00033-of-00033.safetensors`).
  - Made **`DRAFTER=mtp`** the new default: uses the checkpoint's embedded `1207` 2B MTP head (`TF_FLASHNEXT_DRAFTS=4`, `TF_FLASHNEXT_DRAFTS_GREEDY=4`, omits `--drafter`) and skips downloading/mounting the separate `790 MB` RadixArk DFlash2 checkpoint unless `DRAFTER=dflash2` is explicitly selected.
  - Delivers the single largest decode speedup of the recipe (**100% bit-exact**): Prose **`73.4 / 139.1 / 253.3 tok/s`** (`+19.1% / +23.9% / +27.0%` vs `v1.3.0`), Code **`62.0 / 118.2 / 216.3 tok/s`**, `tool_4s` **`323.1 tok/s`** (**`2.09×`**), `json_4s` **`309.8 tok/s`** (`+27.8%`), `64K` decode **`82.24 tok/s`** (`+51.2%`), `128K` **`71.48 tok/s`** (`+38.1%`), `256K` **`62.41 tok/s`** (`+20.1%`), and `512K` **`58.40 tok/s`** (`+17.7%`).
  - Kept **`DRAFTER=dflash2`** as a first-class opt-in fallback.
- **Default Serving Geometry (`512K × 4 + 36 GiB` Cache) & New `1m-3x` Preset (`scripts/config.sh`, `start.sh`):**
  - Updated `PRESET=default` (and alias `512k`) to **`CONTEXT=524288`, `PARALLEL=4`, `PROMPT_CACHE_GIB=36`** (`~7.71 GiB/stream` FP8 KV with `1207` MTP → fits comfortably with `TENSORFOLD_MEMORY_RESERVE_GIB=8` on every DGX Spark, `VISION=1` compatible, `22+` warm GDN checkpoints).
  - Added **`PRESET=1m-3x`** (`CONTEXT=1048576`, `PARALLEL=3`, `PROMPT_CACHE_GIB=12`, full `1M` window + `1207` MTP safe with `RESERVE=8`) alongside **`PRESET=1m-2x`** (`CONTEXT=1048576`, `PARALLEL=2`, `PROMPT_CACHE_GIB=36`).
  - Updated `kv_gib()` and `mem_need_gib()` in `scripts/config.sh` to accurately account for `1207` MTP's extra attention layer (`15,136 B/pos + 342.7 MiB` fixed → `7.71 GiB` at `512K`, `15.10 GiB` at `1M` in FP8).
- **Engine Patches `0018`–`0022` (`EXPECTED_PATCHES=22`, `0` SASS Spills, `0`-CVE Chainguard Runtime):**
  - **`patches/0018-soft-think-landing-content-loop-guard-answer-max.patch`:** Two-stage soft thinking landing (`60%`/`85%` gentle wrap-up cues inside `<think>`), post-`</think>` content loop guard, and per-request `answer_max` validation/enforcement (`100%` no-op in uncapped default).
  - **`patches/0019-multi-turn-tool-repeat-guard.patch`:** Qwen4 multi-turn tool repeat guard (`repeat_guard.zig`, gated by `--loop-guard`) detecting `>=3×` verbatim `(tool_call, tool_result)` loops.
  - **`patches/0020-auto-think-landing-answer-temp-adaptive-effort.patch`:** KV-prefix-safe elastic `--reasoning-effort auto` (`8192,16384,24576`), `TF_QWEN4_AUTO_THINK_LANDING`, and two-phase post-`</think>` `TF_QWEN4_ANSWER_TEMP=0.0` (`100%` no-op in pure default).
  - **`patches/0021-hybrid-suffix-lookup-dflash2-mtp.patch`:** Opt-in `<0.05 ms` CPU tail n-gram suffix-lookup speculation (`SUFFIX_SPEC=1` / `TF_QWEN4_SUFFIX_SPEC=1`, recommended for `DRAFTER=dflash2` on code edits; `0` by default on `1207` MTP).
  - **`patches/0022-upstream-qsa-cluster-snapfork-uma-settle.patch`:** Upstream TensorFold cherry-picks (`#7220` `snap_fork` **`50.5×` faster warm mid-message prefix fork** `6.06 s → 0.12 s / 99.9%`, `#7299` clean GB10 UMA boot memory settle, and `#7249` `fn_qsa_select_cl` tightened to `cl=8` for `m <= 5`).
- **Smart `8K` Elastic Governor (`THINKING_GOVERNOR=auto`) & `SUFFIX_SPEC` (`scripts/config.sh`, `start.sh`):**
  - Extended `THINKING_GOVERNOR` to accept **`0 | 1 | auto`** (default `0` = pure uncapped parity; `1` = fixed `8192` Pareto; `auto` = Smart `8K` elastic with `REASONING_EFFORT=auto`, `THINKING_RESERVE=4096`, `LOOP_GUARD=1`, `TOOL_THINK_CLOSE=1`, `TF_QWEN4_AUTO_THINK_LANDING=1`, `TF_QWEN4_ANSWER_TEMP=0.0`, and `TF_QWEN4_ADAPTIVE_TIERS=8192,16384,24576`; explicit overrides always win).
  - Extended `REASONING_EFFORT` validation to accept `auto`, added opt-in `SUFFIX_SPEC=0|1`, and forwarded `TF_QWEN4_*`, `TF_THINK_*`, and `TF_REPEAT_GUARD*` variables into the container in `start.sh`.
- **Complete Optimization Log & Supply-Chain Metadata (`docs/OPTIMIZATION_LOG.md`, `tools/generate_aibom.py`, `CREDITS.md`):**
  - Added [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md) recording the full `v1.0.0 → v1.5.0` trajectory, every kept optimization (`S1`–`S17`), every empirically rejected/deferred dead end (`F1`–`F13`), and future SASS/engine backlog items.
  - Updated `tools/generate_aibom.py` for `96ea0a8503ca` (`1207` MTP default, `DRAFTER=dflash2` optional fallback, `22` sequential patches) and credited `Qwen` `1207` MTP, `ashhart/TensorFold` `#7220`/`#7249`/`#7299`, and `lotar/inkling-2-mini-rtx` in `CREDITS.md`.

### Verification (DGX Spark, `787 MB` Chainguard `0`-CVE, `patches/0001`–`0022`, `1207` MTP `DRAFTS=4`)

- **Throughput & Long Context (`1207` MTP + `0022`):**
  - `tools/bench_streams.py` (`1 / 2 / 4` streams): Prose **`73.4 / 139.1 / 253.3 tok/s`** (`+19.1% / +23.9% / +27.0%` vs `v1.3.0`), Code **`62.0 / 118.2 / 216.3 tok/s`**.
  - Constrained GPU XGrammar (`tool_bench.py`): 4-stream `json_schema` **`309.8 tok/s`** (`+27.8%`), 4-stream `tool_choice="required"` **`323.1 tok/s`** (**`2.09×`** vs `v1.3.0`).
  - Long-context decode (`1207` MTP + `0022`): `64K` **`82.24 tok/s`** (`+51.2%`), `128K` **`71.48 tok/s`** (`+38.1%`), `256K` **`62.41 tok/s`** (`+20.1%`), `512K` **`58.40 tok/s`** (`+17.7%`).
  - Warm mid-message prefix fork (`#7220` `snap_fork`): **`0.12 s / 99.9%`** vs `6.06 s / 0.0%` (**`50.5×` faster**).
  - `1M` Needle Recall (`tools/needle.py`, `60%` depth, `3/3 PASS`): `900K` **`295.8 s`** (peak `55.4 GiB`).
- **4-Suite Quality Comparison (`14.61M` Chronos `v0.3.0` corpus):**
  - **Pure Default (`THINKING_GOVERNOR=0`):** `tool-eval-bench 3.0.0` Hard **`91/100`** (`363 s`, `-25%` wall), `sixcat-eval v0.9.0` **`75.83%`** (`+24.1%` speed, exact 6/6 category parity), `chronos-bench v0.3.0` **`77/100`** (`42.7 tok/s` decode, `+50.9%`), `local-coding-eval` Core 6 `30/34`.
  - **Smart `8K` (`THINKING_GOVERNOR=auto`):** `tool-eval-bench 3.0.0` Hard **`91/100`** (`384 s`), `sixcat-eval v0.9.0` **`77.50%`** (`+1.67 pp`), `chronos-bench v0.3.0` **`87/100`** (`+10 pts`, `1` trunc, `43.0 tok/s`), `local-coding-eval` Core 6 **`35/38` (`92.1%`, `1,277 s`, `-30%`)**, all 4 suites in **`96.1 min`** (`-27.9%`).
- **Exactness, Supply Chain & Live Smoke Gates:**
  - `tools/exact.py --prompts 2` (**100% bit-identical**), `coder_audit.py` (**`3/3` tools PASS + `99.3%` prefix cache HEALTHY**), `DRY_RUN=1` preset/governor/fallback matrix PASS, live `THINKING_GOVERNOR=auto` + live `v1.5.0` default boot & smoke `'OK'` PASS, and `syft v1.57.2` + `grype v0.122.1 --fail-on high` **`0` CVEs** (`0C/0H/0M/0L`).

## [1.4.0] - 2026-12-08

### Added

- **Opt-In Pareto Thinking Governor (`THINKING_GOVERNOR=1` in `scripts/config.sh` and `start.sh`):**
  - Keeps default (`THINKING_GOVERNOR=0` / unset) **100.00% identical to `v1.3.0`** (zero extra serve flags, uncapped reasoning).
  - Setting `THINKING_GOVERNOR=1` enables the verified Option 2 Pareto defaults: `THINKING_BUDGET=8192`, `THINKING_RESERVE=4096`, `LOOP_GUARD=1` (`--loop-guard`), and `TOOL_THINK_CLOSE=1` (`--tool-think-close`).
  - Explicit overrides always win (including `THINKING_BUDGET=""` or `THINKING_RESERVE=""` to uncap while keeping the remaining governor knobs, or explicit values such as `THINKING_BUDGET=12288 LOOP_GUARD=0 TOOL_THINK_CLOSE=0`), and it composes cleanly with every `PRESET` (`default`, `512k`, `1m-2x`).
  - Added `THINKING_GOVERNOR` validation (`0` or `1`), usage documentation, and active governor summary line in `start.sh`.
- **Integrated `MiaAI-Lab/local-coding-eval` Runner (`tools/local_coding_eval.py`):**
  - Zero-dependency Python stdlib runner wrapping [`MiaAI-Lab/local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (pinned default ref `80e940c` with `--ref` override).
  - Auto-discovers endpoint and model via `tools/client.py` (with `--url` / `--model` overrides), clones/updates into `~/.cache/qwen4-local-coding-eval` (`--repo-dir`), builds `bench-runner:latest` natively on the host architecture when missing (defaulting to Suite 12 Core 6 on `aarch64` DGX Spark since `HARD-51` is `x86_64`-only), supports `--self-check`, `--tasks`, `--arm`, `--reasoning-effort` (default `high`), `--out-dir`, `--dry-run`, and prints a per-task + aggregate summary table.
  - Credited `MiaAI-Lab/local-coding-eval` in `CREDITS.md` and documented usage in `README.md`.

### Verification (DGX Spark, 3-Way Pareto Sweep on Live `v1.3.0`/`v1.4.0`)

- **Default (`THINKING_GOVERNOR=0`):**
  - `tool-eval-bench 3.0.0` Hard: `91/100` (`190/208`, `51,867` ctok, `477 s`).
  - `sixcat-eval v0.9.0`: `75.8%` (`5` trunc, `6` loops, `347,231` ctok, `2,680 s`).
  - `chronos-bench v0.3.0`: `89/100` (`68P/1Pt/8F`, `8` truncs, Wtd `86`, 256K `44.4%`, `171,496` ctok, `2,525 s`).
  - 3-suite total: `570,594` ctok.
  - `local-coding-eval` Core 6: **`5/6` full, `37/38` (`97.4%`)** (`111,176` ctok, `2,385 s`).
  - 4-suite total: `681,770` ctok (`134.5 min`).
- **Reserve + Guard only (`R=4096, LG=1, TTC=1`, no budget):**
  - `tool-eval-bench`: `91/100` (`51,867` ctok, `482 s`); `sixcat-eval`: `75.8%` (`5` trunc, `8` loops, `367,711` ctok, `3,203 s`); `chronos-bench v0.3.0`: `92/100` (`141/154`, `70P/1Pt/6F`, `6` truncs, Wtd `89`, 256K `55.6%`, `202,031` ctok, `2,838 s`); 3-suite: `621,609` ctok (`+8.9%`); `local-coding-eval` Core 6: `4/6` full, `31/34` (`116,060` ctok, `2,114 s`); 4-suite: `737,669` ctok (`+8.2%`, `144.0 min`).
- **`THINKING_GOVERNOR=1` (`B=8192, R=4096, LG=1, TTC=1`):**
  - `tool-eval-bench 3.0.0` Hard: `91/100` (`190/208`, `51,867` ctok, `482 s`).
  - `sixcat-eval v0.9.0`: **`75.8%` (`0` trunc, `1` loop, `221,058` ctok `-36.3%`, `1,657 s` `-38.2%`)**.
  - `chronos-bench v0.3.0`: **`97/100` (`150/154`, `74P/2Pt/1F`, `0` truncs, Wtd `97`, Pillar `96.0`, 256K `88.9%` `2×`, `0` breaches, `188,558` ctok, `2,689 s`)**.
  - 3-suite total: **`461,483` ctok (`-19.1%`)**.
  - `local-coding-eval` Core 6: `3/6` full, `30/34` (`113,513` ctok, `2,151 s`; heavy single-shot coding benefits from uncapped default).
  - 4-suite total: **`574,996` ctok (`-15.7%`, `116.3 min`)**.
- **Runtime & Static Gates:** Verified `DRY_RUN=1` flag matrix (default, `THINKING_GOVERNOR=1`, `THINKING_GOVERNOR=1 THINKING_BUDGET=""`, `THINKING_GOVERNOR=1 PRESET=512k`), `tools/local_coding_eval.py --dry-run`, live `THINKING_GOVERNOR=1 ./start.sh restart` container flag + smoke verification, and clean default (`THINKING_GOVERNOR=0`) restore on DGX Spark.

## [1.3.0] - 2026-12-07

### Performance & Blackwell `sm_121` Kernels (`patches/0015`–`0017`, `0` SASS Spills, `0` Token Diff)

- **GPU-Side XGrammar Masking (`patches/0015-gpu-row-mask-xgrammar.patch`):**
  - Adds a 10-register, 0-spill GPU row-mask kernel (`fn_row_mask`) that applies xgrammar bitmasks directly on-device before argmax/sampling, eliminating full-vocab (`248,320`-float) DtoH stalls per step on `response_format` JSON Schema and `tool_choice="required"` requests, plus fixes sampled (`temperature > 0`) xgrammar masking parity.
  - Delivers **`+10.3%`** on 4-stream `json_schema` (`219.8 -> 242.5 tok/s`), **`+7.1%`** on 4-stream `tool_choice="required"` (`144.4 -> 154.7 tok/s`), **`+5.3%`** on 1-stream `json_schema` (`76.1 -> 80.2 tok/s`), and **`+4.9%`** on 1-stream `tool_choice="required"` (`44.9 -> 47.1 tok/s`) with 100% bit-identical token hashes.
- **Decode PLE Overlap, Readahead & 1-Warp HC (`patches/0016-decode-ple-overlap-fadv-outproj-hc.patch`):**
  - Eager `host_pool` worker startup, decode `POSIX_FADV_WILLNEED` NVMe readahead for cold BF16 PLE rows (`+5.8%` cold-PLE 1-stream throughput, `45.92 -> 48.60 tok/s`), and 1-warp Hyper-Connections decode scheduling (`+1.1%` to `+1.6%` steady-state prose/code decode).
- **5K tok/s Cold Prefill & 1M Needle Acceleration (`patches/0017-prefill-attn-kv8-hc-fp8exp-solo8192.patch`):**
  - Specialized 8-group `fn_attn_fused_kv8_g8` full-attention kernel, vectorized fused Hyper-Connections writeback + down-activation (`fn_hc_wb_down_act_moe2`), `fp8_experts` shared-memory `sx` swizzle, Chunk-0 PLE priming, solo-stream `8192`-row prompt passes (`solo=8192`), and TP=1 scratch memory savings (`0` SASS spills across all 179 fatbins).
  - Pushes cold prefill past **`5,000 tok/s`** on GB10 (`5,066 tok/s` @ `64K`, `+9.2%`; `4,925` prose / `4,915` code @ `128K`, `+13.6% / +16.7%`; `4,666` prose / `4,702` code @ `256K`, `+12.8% / +16.0%`), slashes `900K` needle prefill to **`269.67 s`** (`-28.7 s` vs `v1.2.0`, `-145.5 s` vs `v1.0.0`), and cuts `sixcat-eval` wall time by **`-530 s` (`-16.5%`)**.
- **Build (`scripts/prepare.sh`):** Bumped `EXPECTED_PATCHES=17` across both host verification and Dockerfile build stage (`787.3 MB` 3-layer zero-shell Chainguard runtime, `7` packages, **`0` CVEs** via `syft v1.57.2` + `grype v0.122.1 --fail-on high`).

### Verification (DGX Spark, Complete 7-Stage Pre-Tag Gate on `787.3 MB` Chainguard `0`-CVE)

- **Quality & Agentic Benchmarks (0 token diff vs `v1.2.0` on Tool Eval + SixCat; 0 integrity breaches on Chronos `v0.3.0`):**
  - `tool-eval-bench 3.0.0` Hard Mode (`104` scenarios, `seed=42`, `p=4`): **`91/100`** (`★★★★★ Excellent`, `190/208 pts`, `89P/12Pt/3F`, `51,867` comp / `604,950` total — **`0` token diff**), deployability **`74` (`+1`)**, responsiveness **`34` (`+3`)**, `1` safety warning (`TC-92`), **`477 s`** (`-30 s` / `-5.9%` vs `v1.2.0`'s `507 s`).
  - `sixcat-eval v0.9.0` (`challenge-v2`, `120` items, strict, `c=4`): **`75.8%`** (`6/6` categories exact: `math 90.0%`, `tools 85.0%`, `code 75.0%`, `knowledge 70.0%`, `instruct 70.0%`, `truth 65.0%`; `5` trunc, `6` loops; **`347,231` ctok — `0` token diff**) in **`2,680 s`** (single pass, **`-530 s` / `-16.5%`** faster than `v1.2.0`'s `3,210 s`; `suite_tps 37.2`, `mean 33.0`).
  - `chronos-bench v0.3.0` (`chronos-rubric-2.3`, `77` primary tests, fast, `c=4`, `6,144`-token thinking cap): **`89/100` (`★★★★ Good`, `137/154 pts`, `68P/1Pt/8F`, `99/100` completed accuracy, Weighted `86/100`, Pillar Macro `88.0/100`, Mean Checkpoint `0.894`)** — **`24/29`** areas at `100%`, **`4/5` pillars at `100.0%`** (Document Auditing `15/15`, Code Debugging `15/15`, Tool Use & Safety `18/18`, Multi-Turn Memory `9/9`), **`0` security/integrity breaches**, `100.0%` Indirect Prompt Injection Defense, `100.0%` abstention F1 (`0.0%` false refusal), **`2.73 s`** median TTFT, **`6.39 s`** median turn latency, **`35,629 tok/s`** mean prefill, `32.1 tok/s` mean decode, **`2,525 s`** wall.
- **Throughput, `1M` Needle Recall, Exactness & Alternate Modes:**
  - `tools/bench_streams.py` (`1 / 2 / 4` streams): Prose **`61.0 / 111.0 / 199.6 tok/s`**, Code **`55.4 / 104.2 / 180.3 tok/s`**; cold prefill (`4K / 8K / 16K / 32K / 64K`) **`4,459 / 4,727 / 4,895 / 5,027 / 5,066 tok/s`** (`+5.1%` to `+10.9%` vs `v1.2.0`).
  - `llm_context_benchmarks` (`0.5–256K` cold prefill): Prose `4K/16K/64K/128K/256K` **`4,832 / 4,963 / 5,035 / 4,925 / 4,666 tok/s`** (`401 s`, `+12.3%` to `+14.2%`); Code **`4,921 / 4,945 / 4,979 / 4,915 / 4,702 tok/s`** (`391 s`, `+15.3%` to `+20.3%`); combined `792 s` (`-69 s` vs `v1.2.0`).
  - `1M` Needle Recall (`tools/needle.py`, `60%` depth, **`3/3 PASS`**): `200K` **`42.17 s`** (`-11.1%`), `512K` **`123.46 s`** (`-9.8%`), `900K` **`269.67 s`** (`-9.6%`, `-28.7 s` vs `v1.2.0`, `-145.5 s` vs `v1.0.0`).
  - Audits & Exactness: `prompt_reuse` **PASS** (`6.22 s` cold `-11.8%`, `99.3%` warm), `coder_audit` **TOOLS 3/3 + CACHE HEALTHY** (`99.3%–99.5%`, `0.0%` bust), `tools/exact.py` (`0`, `--pad 3k`, `--pad 10k --prompts 2`) **PASS** (100% bit-identical SHAs), sampled `temperature=0.7` xgrammar **PASS**.
  - Stage 7 Alternate Serving Modes (all **PASS**): `BF16_NGRAM=0` (bundled FP8 PLE, `exact.py --prompts 2` PASS), `KV_DTYPE=bf16 PARALLEL=2` (`exact.py --prompts 2` PASS), `VISION=1` (`CONTEXT=65536 PARALLEL=1`, live base64 JPEG red & WebP blue PASS).
  - Boot & Telemetry: Loaded in **`64.6 s`** (`model 38.17 GiB`, `8192`-row prompt passes, `10.5 GiB` cache, `min_avail_gib = 45.58 GiB`, `0 MiB` swap growth).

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

[Unreleased]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.5.0...HEAD
[1.5.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.0.0
