# Credits

This repository is a thin layer of scripts and CUDA/Zig patches. Almost everything that makes it work was built by others. Its own work is licensed under the Apache License, Version 2.0 ([`LICENSE`](LICENSE)). The image `scripts/prepare.sh` builds also carries TensorFold's license files from the pinned checkout.

## Model

- **[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** by the Qwen team: the 35B-A3B hybrid DeltaNet + GQA mixture-of-experts model with 20B n-gram PLE embeddings, block-wise 128×128 E4M3 FP8 routed experts, and the **`1207` embedded 2B Multi-Token Prediction (MTP) head** (`96ea0a8503ca`, default drafter in `v1.5.0`), plus its tokenizer and chat template. Apache-2.0.
- **[Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** by RadixArk: the opt-in fallback 5-layer DFlash2 block-diffusion draft model (`DRAFTER=dflash2`; 8-token blocks, 2,048-token sliding window, rank-256 top-16 candidate selector). Read unmodified from its pinned revision.
- **[DFlash](https://github.com/z-lab/dflash)** by Jian Chen, Yesheng Liang and Zhijian Liu (z-lab, MIT): block diffusion for speculative decoding, the method the draft model and its serving follow.

## Engine

- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([ashhart](https://github.com/ashhart)) and the TensorFold contributors: the Zig engine (`tensorfold-native`), its lane rounds, Flash Next CUDA kernels, embedded MTP & DFlash2 drafter architectures, and upstream improvements cherry-picked in patch `0022` (`#7220` `snap_fork`, `#7249` `fn_qsa_select_cl`, and `#7299` GB10 UMA memory settle). Apache-2.0 (code before 0.6.0 also MIT).
- **[xgrammar](https://github.com/mlc-ai/xgrammar)** by the MLC-AI team (Apache-2.0): `libtfgrammar.so`, built from the patched tree over xgrammar `v0.2.8` at its pinned commit (its license, NOTICE and dlpack's license ship in the image).
- **[libjpeg-turbo](https://libjpeg-turbo.org)** 3.1.4.1 (IJG, BSD-3-Clause and zlib licenses) and **[libwebp](https://chromium.googlesource.com/webm/libwebp)** 1.6.0 (BSD-3-Clause) by their authors: the JPEG and WebP decoders, built in the image (licenses under `LICENSES-codecs`).
- **[Zig](https://ziglang.org)** by the Zig Software Foundation and contributors.
- **NVIDIA**: the [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) the image is based on.

## Recipe

- **MiaAI-Lab** (Mia's AI Lab): this repository's scripts and `tools/` verification harness, adapted from its [Inkling 2 Mini](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) and [Qwen3.8 Flash Next](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold) DGX Spark TensorFold recipes.
- **[local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval)** by MiaAI-Lab: the isolated Docker-sandboxed Backend + Frontend coding evaluation suite (Suite 12 / Core 6) wrapped by `tools/local_coding_eval.py`.
- **[inkling-2-mini-rtx](https://github.com/lotar/inkling-2-mini-rtx)** by [lotar](https://github.com/lotar): design inspiration for engine-native thinking landing, content loop guard, and multi-turn tool repeat guard patterns adapted for Qwen4 in patches `0018`–`0020`.
