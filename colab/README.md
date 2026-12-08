# Running & A/B-Testing Qwen4-35B-A3B-FP8 on Google Colab G4 (RTX PRO 6000 96 GB)

This directory brings your **Qwen4-35B-A3B-FP8** TensorFold recipe (`patches/0001`–`0014`, `BF16_NGRAM=1`, `DFlash2 nvfp4`) to **Google Colab G4 (1× NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, `sm_120`, `x86_64`)** and pairs it with an A/B switcher for testing [`proxy/qwen4_consensus_proxy.py`](../proxy/qwen4_consensus_proxy.py) (`stock` vs `ours`).

## Resource Budget on RTX PRO 6000 (96 GB VRAM)

| Component | Footprint | Notes |
| --- | ---: | --- |
| `Qwen4-35B-A3B-FP8` + `DFlash2 nvfp4` weights | `37.64 GiB` VRAM | Identical to DGX Spark |
| `CONTEXT=262144` × `PARALLEL=8` (`KV_DTYPE=fp8`) | `~27.4 GiB` VRAM | `3.42 GiB`/lane; runs Quorum-2 `N=4` & Wave-2 `N=7` in parallel |
| `PROMPT_CACHE_GIB=24` (GDN checkpoints + QSA prefix cache) | `24.0 GiB` VRAM | Leaves `~4 GiB` reserve inside 96 GB VRAM |
| `BF16_NGRAM=1` PLE shards (zero-copy NVMe `pread`) | `0 GiB` VRAM / `~95 GiB` disk | Set `BF16_NGRAM=0` for `~57 GiB` disk (faster ephemeral downloads) |

---

## Step 1 — One-Time Setup on Colab G4 (Notebook Cell or Terminal)

Mount Google Drive first (optional, strongly recommended so the compiled `sm_120` binary tarball restores in ~30s on future Colab sessions instead of rebuilding for ~10 min):

```python
from google.colab import drive
drive.mount("/content/drive")
```

Then run setup inside a Colab cell (`!bash ...`) or terminal:

```bash
git clone -b exp/colab-g4-consensus-proxy https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git /content/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold
cd /content/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold

# Optional: set an API key (persisted in /content/qwen4/secret.env)
mkdir -p /content/qwen4
echo "TENSORFOLD_API_KEY=$(openssl rand -hex 24)" > /content/qwen4/secret.env
chmod 600 /content/qwen4/secret.env

# Build (or restore from Drive cache) tensorfold-native sm_120 + download & SHA-256 verify weights
bash colab/qwen4_colab_g4.sh setup
```

> **Tip (tight Colab disk):** If your Colab G4 VM has `<105 GB` free SSD, run `BF16_NGRAM=0 bash colab/qwen4_colab_g4.sh setup` (~57 GB disk).
> **Tip (`run_python` opt-in):** `CONSENSUS_PY_TOOL=0` by default so LLM-generated Python is never executed next to a mounted `/content/drive`. Unmount Drive (`drive.flush_and_unmount()`) before setting `CONSENSUS_PY_TOOL=1`.

---

## Step 2 — Run BEFORE (`stock`) vs AFTER (`ours`) A/B Tests

Both arms serve on **`http://127.0.0.1:8888/v1`** under model ID **`Qwen4-35B-A3B-FP8`**, so every benchmark harness runs unchanged between arms.

### Arm A — `stock` (direct `tensorfold-native`, no proxy)

```bash
bash colab/switch_g4_arm.sh stock
source /content/qwen4/secret.env

# 1. Existing Qwen4 engine & exactness checks
python3 tools/exact.py
python3 tools/bench_streams.py http://127.0.0.1:8888
python3 tools/prompt_reuse.py 30000 4 --other

# 2. Failure-mode & throughput suite (adapted from lotar/inkling-2-mini-rtx)
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8888 --direct-url http://127.0.0.1:8888 \
  --model Qwen4-35B-A3B-FP8 --tag qwen4_stock --out results_stock.json

TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  python3 benchmarks/test_overflow_265k.py --base-url http://127.0.0.1:8888 --direct-url http://127.0.0.1:8888 \
  --model Qwen4-35B-A3B-FP8 --tag qwen4_stock --out overflow_stock.json
```

### Arm B — `ours` (`tensorfold-native` on `:8889` behind `qwen4_consensus_proxy.py` on `:8888`)

```bash
bash colab/switch_g4_arm.sh ours
source /content/qwen4/secret.env

# 0. Check startup capability probe (logprobs / thinking_budget / gating mode)
curl -s http://127.0.0.1:8888/health | python3 -m json.tool

# 1. 6-gate proxy E2E verification (health, models, Quorum-2, context-clamp, compaction, SSE)
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  BASE_URL="http://127.0.0.1:8888" \
  MODEL="Qwen4-35B-A3B-FP8" \
  python3 benchmarks/e2e_verify.py

# 2. Verify bit-exact parity on the -direct route
python3 tools/exact.py --model Qwen4-35B-A3B-FP8-direct || python3 tools/exact.py

# 3. Same 7-test benchmark + >262K overflow cliff suite
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8888 \
  --model Qwen4-35B-A3B-FP8 --tag qwen4_ours --out results_ours.json

TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  python3 benchmarks/test_overflow_265k.py --base-url http://127.0.0.1:8888 \
  --model Qwen4-35B-A3B-FP8 --tag qwen4_ours --out overflow_ours.json
```

---

## Step 3 — Run `MiaAI-Lab/local-coding-eval` (`Suite 12`) & Your Spark Suite Over SSH Tunnel

Because `local-coding-eval` grades inside Docker (`bench-runner:latest`) and Colab G4 has no Docker, run `harness.py` (and `tool-eval-bench`, `sixcat-eval`, `chronos-bench`) from your local machine or DGX Spark over the SSH tunnel:

```bash
# On your Docker host (switches Colab arm + forwards 127.0.0.1:8888):
REMOTE=1 SESSION=qwen4 bash colab/switch_g4_arm.sh stock

# Run Suite 12 against stock:
python3 harness.py \
  --arm qwen4_35b_stock \
  --base-url http://127.0.0.1:8888/v1 \
  --api-key "$TENSORFOLD_API_KEY" \
  --model Qwen4-35B-A3B-FP8 \
  --reasoning-effort high \
  --out results/suite12

# Flip to ours and re-run the exact same Suite 12 + your Spark benchmarks:
REMOTE=1 SESSION=qwen4 bash colab/switch_g4_arm.sh ours

python3 harness.py \
  --arm qwen4_35b_ours \
  --base-url http://127.0.0.1:8888/v1 \
  --api-key "$TENSORFOLD_API_KEY" \
  --model Qwen4-35B-A3B-FP8 \
  --reasoning-effort high \
  --out results/suite12

python3 compare.py
```

---

## Using the Same Proxy Directly on DGX Spark

Once Colab G4 numbers look good, toggle the exact same proxy on DGX Spark with one environment variable (your 0-CVE Chainguard container stays unchanged):

```bash
PROXY=0 ./start.sh restart    # stock: direct tensorfold-native on :8888
PROXY=1 ./start.sh restart    # ours:  engine on 127.0.0.1:8889 + qwen4_consensus_proxy on :8888
./stop.sh                     # cleanly stops both proxy and container
```
