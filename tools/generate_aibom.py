#!/usr/bin/env python3
"""Generate a CycloneDX 1.6 Recipe + AI-BOM JSON document from scripts/config.sh,
scripts/prepare.sh, and patches/*.patch using Python stdlib only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import uuid
from typing import Any

TOOL_NAME = "generate_aibom.py"
TOOL_VERSION = "1.2.0"
REPO_GROUP = "devopsfortunato"
REPO_NAME = "Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold"
REPO_URL = f"https://github.com/{REPO_GROUP}/{REPO_NAME}"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BOM_UUID_NAMESPACE = uuid.UUID("7f1f3d9a-4f4c-5b8d-9f4e-31a8f0c8f2b1")


def parse_config_sh(config_path: pathlib.Path) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
    """Extract pinned scalar variables and multiline SHA-256 manifests from scripts/config.sh."""
    text = config_path.read_text(encoding="utf-8")
    scalars: dict[str, str] = {}
    manifests: dict[str, list[tuple[str, str]]] = {}

    # 1. Multiline single-quoted manifests: VAR='sha256  path\n...'
    manifest_re = re.compile(r"^([A-Z0-9_]+_SHA256_MANIFEST)='(.*?)'\s*$", re.MULTILINE | re.DOTALL)
    for m in manifest_re.finditer(text):
        key, body = m.group(1), m.group(2)
        entries: list[tuple[str, str]] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed manifest line in {key}: {raw_line!r}")
            digest, rel_path = parts[0].lower(), parts[1].strip()
            if not HEX64_RE.match(digest):
                raise ValueError(f"Invalid SHA-256 in {key} for {rel_path}: {digest!r}")
            entries.append((digest, rel_path))
        manifests[key] = entries

    # 2. Scalar assignments: VAR="${VAR:-default}", VAR="default", VAR='default', or VAR=default
    scalar_default_re = re.compile(r'^([A-Z0-9_]+)="\$\{\1:-([^}"]*)\}"(?:\s+#.*)?$')
    scalar_quoted_re = re.compile(r'^([A-Z0-9_]+)=(["\'])([^"\']*)\2(?:\s+#.*)?$')
    scalar_bare_re = re.compile(r'^([A-Z0-9_]+)=([^\s"\'#$]+)(?:\s+#.*)?$')

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "_SHA256_MANIFEST=" in line:
            continue
        m = scalar_default_re.match(line)
        if m:
            scalars[m.group(1)] = m.group(2)
            continue
        m = scalar_quoted_re.match(line)
        if m:
            scalars[m.group(1)] = m.group(3)
            continue
        m = scalar_bare_re.match(line)
        if m:
            scalars[m.group(1)] = m.group(2)

    return scalars, manifests


def parse_expected_patches(prepare_path: pathlib.Path) -> int:
    text = prepare_path.read_text(encoding="utf-8")
    m = re.search(r"^EXPECTED_PATCHES=(\d+)\s*$", text, re.MULTILINE)
    if not m:
        raise ValueError(f"Could not parse EXPECTED_PATCHES from {prepare_path}")
    return int(m.group(1))


def collect_patches(repo_root: pathlib.Path, expected_count: int) -> list[dict[str, Any]]:
    patch_dir = repo_root / "patches"
    files = sorted(patch_dir.glob("*.patch"))
    if len(files) != expected_count:
        raise ValueError(f"Expected {expected_count} patches/*.patch, found {len(files)}")

    patches: list[dict[str, Any]] = []
    for idx, p in enumerate(files, start=1):
        prefix = f"{idx:04d}-"
        if not p.name.startswith(prefix):
            raise ValueError(f"Patch {p.name} out of sequence (expected prefix {prefix})")
        raw = p.read_bytes()
        if not raw:
            raise ValueError(f"Patch {p.name} is empty")
        digest = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", errors="strict")
        subj_m = re.search(r"^Subject:\s*(?:\[PATCH[^\]]*\]\s*)?(.+)$", text, re.MULTILINE)
        if subj_m:
            subject = subj_m.group(1).strip()
        else:
            subject = p.stem[len(prefix) :].replace("-", " ")
        patches.append(
            {
                "index": f"{idx:04d}",
                "filename": p.name,
                "rel_path": f"patches/{p.name}",
                "sha256": digest,
                "bytes": len(raw),
                "subject": subject,
            }
        )
    return patches


def detect_version(repo_root: pathlib.Path, explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    git_dir = repo_root / ".git"
    if git_dir.exists():
        for cmd in (
            ["git", "-C", str(repo_root), "describe", "--tags", "--exact-match"],
            ["git", "-C", str(repo_root), "describe", "--tags", "--always"],
        ):
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
    changelog = repo_root / "CHANGELOG.md"
    if changelog.is_file():
        m = re.search(
            r"^## \[([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)\]",
            changelog.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if m:
            return f"v{m.group(1)}"
    return "0.0.0-dev"


def detect_timestamp(repo_root: pathlib.Path, explicit: str | None, deterministic: bool) -> str:
    if explicit:
        return explicit
    sde = os.environ.get("SOURCE_DATE_EPOCH")
    if sde and sde.isdigit():
        return dt.datetime.fromtimestamp(int(sde), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if deterministic:
        if (repo_root / ".git").exists():
            res = subprocess.run(
                ["git", "-C", str(repo_root), "log", "-1", "--format=%cI"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                parsed = dt.datetime.fromisoformat(res.stdout.strip())
                return parsed.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return "1970-01-01T00:00:00Z"
    return dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def require_scalar(scalars: dict[str, str], key: str, *, sha256: bool = False) -> str:
    if key not in scalars or not scalars[key]:
        raise ValueError(f"Missing required variable {key} in scripts/config.sh")
    val = scalars[key]
    if sha256:
        val = val.lower()
        if not HEX64_RE.match(val):
            raise ValueError(f"Invalid SHA-256 for {key}: {val!r}")
    return val


def parse_pinned_image(ref: str, var_name: str) -> dict[str, str]:
    m = re.match(r"^([^:@]+)(?::([^@]+))?@sha256:([0-9a-f]{64})$", ref.strip())
    if not m:
        raise ValueError(f"{var_name} must be pinned by @sha256 digest: {ref!r}")
    repo_full, tag, digest = m.group(1), m.group(2) or "", m.group(3)
    parts = repo_full.split("/")
    name = parts[-1]
    group = "/".join(parts[:-1]) if len(parts) > 1 else ""
    return {
        "full": ref.strip(),
        "repo_full": repo_full,
        "group": group,
        "name": name,
        "tag": tag,
        "digest": digest,
    }


def make_hf_file_component(
    bom_ref: str,
    repo: str,
    rev: str,
    rel_path: str,
    sha256: str,
    role: str,
    extra_refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ext_refs: list[dict[str, Any]] = [
        {
            "type": "distribution",
            "url": f"https://huggingface.co/{repo}/resolve/{rev}/{rel_path}",
            "comment": role,
            "hashes": [{"alg": "SHA-256", "content": sha256}],
        }
    ]
    if extra_refs:
        ext_refs.extend(extra_refs)
    return {
        "bom-ref": bom_ref,
        "type": "file",
        "name": rel_path,
        "version": rev[:12],
        "hashes": [{"alg": "SHA-256", "content": sha256}],
        "externalReferences": ext_refs,
        "properties": [
            {"name": "ai:artifact_role", "value": role},
            {"name": "ai:hf_repo", "value": repo},
            {"name": "ai:hf_revision", "value": rev},
        ],
    }


def build_aibom(
    repo_root: pathlib.Path,
    version: str,
    timestamp: str,
    serial_number: str | None,
    deterministic: bool,
) -> dict[str, Any]:
    config_path = repo_root / "scripts" / "config.sh"
    prepare_path = repo_root / "scripts" / "prepare.sh"
    scalars, manifests = parse_config_sh(config_path)
    expected_patches = parse_expected_patches(prepare_path)
    patches = collect_patches(repo_root, expected_patches)

    # Required pinned scalars
    model_repo = require_scalar(scalars, "MODEL_REPO")
    model_rev = require_scalar(scalars, "MODEL_REV")
    target_shards = int(require_scalar(scalars, "TARGET_SHARDS"))

    bf16_repo = require_scalar(scalars, "BF16_NGRAM_REPO")
    bf16_rev = require_scalar(scalars, "BF16_NGRAM_REV")
    bf16_shard11_raw_sha = require_scalar(scalars, "BF16_NGRAM_SHARD11_RAW_SHA256", sha256=True)
    bf16_ext11_name = require_scalar(scalars, "BF16_NGRAM_EXTRACTED11_NAME")
    bf16_ext11_sha = require_scalar(scalars, "BF16_NGRAM_EXTRACTED11_SHA256", sha256=True)

    drafter_repo = require_scalar(scalars, "DRAFTER_REPO")
    drafter_rev = require_scalar(scalars, "DRAFTER_REV")
    drafter_name = require_scalar(scalars, "DRAFTER_NAME")
    drafter_sha = require_scalar(scalars, "DRAFTER_SHA256", sha256=True)

    tf_repo = require_scalar(scalars, "TF_REPO")
    tf_ref = require_scalar(scalars, "TF_REF")
    zig_version = require_scalar(scalars, "ZIG_VERSION")
    zig_sha = require_scalar(scalars, "ZIG_SHA256", sha256=True)
    base_img = parse_pinned_image(require_scalar(scalars, "BASE_IMAGE"), "BASE_IMAGE")
    runtime_img = parse_pinned_image(require_scalar(scalars, "RUNTIME_BASE_IMAGE"), "RUNTIME_BASE_IMAGE")
    hf_container_repo = require_scalar(scalars, "HF_CONTAINER_REPO")
    jpeg_version = require_scalar(scalars, "LIBJPEG_TURBO_VERSION")
    jpeg_sha = require_scalar(scalars, "LIBJPEG_TURBO_SHA256", sha256=True)
    webp_version = require_scalar(scalars, "LIBWEBP_VERSION")
    webp_sha = require_scalar(scalars, "LIBWEBP_SHA256", sha256=True)
    xgrammar_repo = require_scalar(scalars, "XGRAMMAR_REPO")
    xgrammar_tag = require_scalar(scalars, "XGRAMMAR_TAG")
    xgrammar_ref = require_scalar(scalars, "XGRAMMAR_REF")

    target_manifest = manifests.get("TARGET_SHA256_MANIFEST", [])
    target_meta_manifest = manifests.get("TARGET_META_SHA256_MANIFEST", [])
    bf16_manifest = manifests.get("BF16_NGRAM_SHA256_MANIFEST", [])
    drafter_meta_manifest = manifests.get("DRAFTER_META_SHA256_MANIFEST", [])

    if len([p for _, p in target_manifest if p.endswith(".safetensors")]) != target_shards:
        raise ValueError(f"TARGET_SHA256_MANIFEST safetensors count does not match TARGET_SHARDS={target_shards}")
    if len(target_manifest) != target_shards + 2:
        raise ValueError(f"Expected {target_shards + 2} entries in TARGET_SHA256_MANIFEST, got {len(target_manifest)}")
    if len(target_meta_manifest) != 6:
        raise ValueError(f"Expected 6 entries in TARGET_META_SHA256_MANIFEST, got {len(target_meta_manifest)}")
    if len(bf16_manifest) != 10:
        raise ValueError(f"Expected 10 entries in BF16_NGRAM_SHA256_MANIFEST, got {len(bf16_manifest)}")
    if len(drafter_meta_manifest) != 1:
        raise ValueError(f"Expected 1 entry in DRAFTER_META_SHA256_MANIFEST, got {len(drafter_meta_manifest)}")

    # 1. Target model: Qwen/Qwen4-35B-A3B-FP8 (33 shards + 2 tokenizers + 6 metadata = 41 files)
    target_files: list[dict[str, Any]] = []
    for digest, rel_path in target_manifest:
        role = "weights-shard" if rel_path.endswith(".safetensors") else "tokenizer"
        target_files.append(
            make_hf_file_component(
                f"model:qwen4-fp8:file:{rel_path}",
                model_repo,
                model_rev,
                rel_path,
                digest,
                role,
            )
        )
    for digest, rel_path in target_meta_manifest:
        target_files.append(
            make_hf_file_component(
                f"model:qwen4-fp8:file:{rel_path}",
                model_repo,
                model_rev,
                rel_path,
                digest,
                "metadata",
            )
        )

    target_model_component: dict[str, Any] = {
        "bom-ref": "model:qwen4-35b-a3b-fp8",
        "type": "machine-learning-model",
        "group": model_repo.split("/")[0],
        "name": model_repo.split("/", 1)[1],
        "version": model_rev,
        "purl": f"pkg:huggingface/{model_repo}@{model_rev}",
        "description": "Qwen4-35B-A3B-FP8 (1207 MTP) hybrid Gated DeltaNet + GQA MoE target checkpoint with embedded 2B MTP default drafter (mounted read-only at /models/qwen4; not bundled in image).",
        "licenses": [{"license": {"id": "Apache-2.0"}}],
        "externalReferences": [
            {"type": "vcs", "url": f"https://huggingface.co/{model_repo}/tree/{model_rev}"},
            {"type": "model-card", "url": f"https://huggingface.co/{model_repo}"},
        ],
        "modelCard": {
            "bom-ref": "modelcard:qwen4-35b-a3b-fp8",
            "modelParameters": {
                "approach": {"type": "self-supervised"},
                "task": "text-generation",
                "architectureFamily": "Hybrid Gated DeltaNet + Grouped-Query Attention Mixture-of-Experts",
                "modelArchitecture": "qwen4_moe (40 layers: 30 GDN + 10 GQA, 256 experts / 8 active + 1 shared, 35B total / 3B active + 20B PLE + 2B MTP, 1M context)",
                "inputs": [{"format": "string"}, {"format": "image"}],
                "outputs": [{"format": "string"}],
            },
            "properties": [
                {"name": "ai:quantization", "value": "FP8 128x128 block-scaled dynamic (BF16 dense)"},
                {"name": "ai:context_length", "value": "1048576"},
                {"name": "ai:hf_revision", "value": model_rev},
                {"name": "ai:pinned_file_count", "value": str(len(target_files))},
            ],
        },
        "components": target_files,
        "properties": [
            {"name": "ai:mount_mode", "value": "host-readonly-volume"},
            {"name": "ai:container_mount", "value": "/models/qwen4"},
            {"name": "ai:default_drafter", "value": "embedded-1207-mtp (TF_FLASHNEXT_DRAFTS=4)"},
        ],
    }

    # 2. BF16 n-gram PLE overlay: Qwen/Qwen4-35B-A3B (10 raw shards + extracted shard 11 = 11 overlay files + raw shard 11 provenance)
    bf16_files: list[dict[str, Any]] = []
    for digest, rel_path in bf16_manifest:
        bf16_files.append(
            make_hf_file_component(
                f"model:qwen4-bf16-ple:file:{rel_path}",
                bf16_repo,
                bf16_rev,
                rel_path,
                digest,
                "bf16-ngram-ple-shard",
            )
        )
    bf16_files.append(
        {
            "bom-ref": f"model:qwen4-bf16-ple:file:{bf16_ext11_name}",
            "type": "file",
            "name": bf16_ext11_name,
            "version": bf16_rev[:12],
            "description": "Extracted BF16 ngram_embedding shards 120..127 derived deterministically from upstream model-00011-of-00033.safetensors.",
            "hashes": [{"alg": "SHA-256", "content": bf16_ext11_sha}],
            "externalReferences": [
                {
                    "type": "source-distribution",
                    "url": f"https://huggingface.co/{bf16_repo}/resolve/{bf16_rev}/model-00011-of-00033.safetensors",
                    "comment": "Upstream raw shard 11 source before ngram_embedding tensor extraction",
                    "hashes": [{"alg": "SHA-256", "content": bf16_shard11_raw_sha}],
                }
            ],
            "properties": [
                {"name": "ai:artifact_role", "value": "bf16-ngram-ple-extracted-shard"},
                {"name": "ai:hf_repo", "value": bf16_repo},
                {"name": "ai:hf_revision", "value": bf16_rev},
                {"name": "ai:source_raw_shard11_sha256", "value": bf16_shard11_raw_sha},
            ],
        }
    )

    bf16_model_component: dict[str, Any] = {
        "bom-ref": "model:qwen4-35b-a3b-bf16-ngram-ple",
        "type": "machine-learning-model",
        "group": bf16_repo.split("/")[0],
        "name": f"{bf16_repo.split('/', 1)[1]}-bf16-ngram-ple",
        "version": bf16_rev,
        "purl": f"pkg:huggingface/{bf16_repo}@{bf16_rev}#ngram_embedding_bf16",
        "description": "Unquantized BF16 ngram_embedding PLE shards (128 shards from Qwen/Qwen4-35B-A3B, ~38.4 GiB NVMe pread overlay).",
        "licenses": [{"license": {"id": "Apache-2.0"}}],
        "externalReferences": [
            {"type": "vcs", "url": f"https://huggingface.co/{bf16_repo}/tree/{bf16_rev}"},
            {"type": "model-card", "url": f"https://huggingface.co/{bf16_repo}"},
        ],
        "modelCard": {
            "bom-ref": "modelcard:qwen4-35b-a3b-bf16-ngram-ple",
            "modelParameters": {
                "approach": {"type": "self-supervised"},
                "task": "per-layer-ngram-embedding-overlay",
                "architectureFamily": "Hybrid Gated DeltaNet + Grouped-Query Attention Mixture-of-Experts",
                "modelArchitecture": "qwen4_moe BF16 ngram_embedding PLE (128 shards, zero-copy NVMe pread)",
                "inputs": [{"format": "string"}],
                "outputs": [{"format": "tensor"}],
            },
            "properties": [
                {"name": "ai:precision", "value": "BF16"},
                {"name": "ai:hf_revision", "value": bf16_rev},
                {"name": "ai:pinned_file_count", "value": str(len(bf16_files))},
                {"name": "ai:source_raw_shard11_sha256", "value": bf16_shard11_raw_sha},
            ],
        },
        "components": bf16_files,
        "properties": [
            {"name": "ai:mount_mode", "value": "host-readonly-overlay"},
            {"name": "ai:default_enabled", "value": "true"},
        ],
    }

    # 3. Draft model: RadixArk/Qwen4-35B-A3B-Dflash2 (model.safetensors + config.json = 2 files)
    drafter_files: list[dict[str, Any]] = [
        make_hf_file_component(
            f"model:dflash2:file:{drafter_name}",
            drafter_repo,
            drafter_rev,
            drafter_name,
            drafter_sha,
            "draft-weights",
        )
    ]
    for digest, rel_path in drafter_meta_manifest:
        drafter_files.append(
            make_hf_file_component(
                f"model:dflash2:file:{rel_path}",
                drafter_repo,
                drafter_rev,
                rel_path,
                digest,
                "metadata",
            )
        )

    drafter_model_component: dict[str, Any] = {
        "bom-ref": "model:qwen4-35b-a3b-dflash2",
        "type": "machine-learning-model",
        "group": drafter_repo.split("/")[0],
        "name": drafter_repo.split("/", 1)[1],
        "version": drafter_rev,
        "purl": f"pkg:huggingface/{drafter_repo}@{drafter_rev}",
        "description": "Opt-in fallback DFlash2 block-diffusion speculative draft model for Qwen4-35B-A3B (used only when DRAFTER=dflash2; mounted read-only at /models/draft; target verifies bit-exact).",
        "externalReferences": [
            {"type": "vcs", "url": f"https://huggingface.co/{drafter_repo}/tree/{drafter_rev}"},
            {"type": "model-card", "url": f"https://huggingface.co/{drafter_repo}"},
        ],
        "modelCard": {
            "bom-ref": "modelcard:qwen4-35b-a3b-dflash2",
            "modelParameters": {
                "approach": {"type": "self-supervised"},
                "task": "speculative-decoding-drafting",
                "architectureFamily": "Block-Diffusion Causal GQA Drafter",
                "modelArchitecture": "DFlash2 (5 causal GQA layers, 0.40B params, block_size=8, target_layer_ids=[19,23,27,31,35], on-device nvfp4 runtime quant)",
                "inputs": [{"format": "tensor"}],
                "outputs": [{"format": "tensor"}],
            },
            "properties": [
                {"name": "ai:checkpoint_precision", "value": "BF16 (0.74 GiB on disk)"},
                {"name": "ai:runtime_quantization", "value": "nvfp4 (434.6 MiB private arena)"},
                {"name": "ai:hf_revision", "value": drafter_rev},
                {"name": "ai:pinned_file_count", "value": str(len(drafter_files))},
            ],
        },
        "components": drafter_files,
        "properties": [
            {"name": "ai:mount_mode", "value": "host-readonly-volume"},
            {"name": "ai:container_mount", "value": "/models/draft"},
            {"name": "ai:default_enabled", "value": "false"},
        ],
    }

    # 4. Engine: TensorFold + sequential patches (pedigree.patches + file sub-components with SHA-256)
    tf_repo_clean = tf_repo[:-4] if tf_repo.endswith(".git") else tf_repo
    pedigree_patches: list[dict[str, Any]] = []
    patch_file_components: list[dict[str, Any]] = []
    for p in patches:
        pedigree_patches.append(
            {
                "type": "unofficial",
                "diff": {"url": f"{REPO_URL}/blob/{version}/{p['rel_path']}"},
                "resolves": [
                    {
                        "type": "enhancement",
                        "id": f"PATCH-{p['index']}",
                        "name": p["filename"],
                        "description": f"{p['subject']} (sha256:{p['sha256']})",
                    }
                ],
            }
        )
        patch_file_components.append(
            {
                "bom-ref": f"patch:{p['index']}:{p['filename']}",
                "type": "file",
                "name": p["rel_path"],
                "version": version,
                "description": p["subject"],
                "licenses": [{"license": {"id": "Apache-2.0"}}],
                "hashes": [{"alg": "SHA-256", "content": p["sha256"]}],
                "properties": [
                    {"name": "patch:sequence", "value": p["index"]},
                    {"name": "patch:size_bytes", "value": str(p["bytes"])},
                ],
            }
        )

    tensorfold_component: dict[str, Any] = {
        "bom-ref": "engine:tensorfold",
        "type": "application",
        "group": "ashhart",
        "name": "TensorFold",
        "version": tf_ref,
        "purl": f"pkg:github/ashhart/TensorFold@{tf_ref}",
        "description": f"TensorFold native Zig + CUDA sm_121 inference engine patched with {len(patches)} sequential patches (0001..{len(patches):04d}).",
        "licenses": [{"expression": "Apache-2.0 AND MIT"}],
        "externalReferences": [
            {"type": "vcs", "url": f"{tf_repo_clean}/tree/{tf_ref}"},
        ],
        "pedigree": {
            "patches": pedigree_patches,
            "notes": f"Applied {len(patches)} sequential unified diffs from patches/0001..{len(patches):04d} onto commit {tf_ref} during image build.",
        },
        "components": patch_file_components,
        "properties": [
            {"name": "engine:cuda_sm", "value": "sm_121"},
            {"name": "engine:patch_count", "value": str(len(patches))},
        ],
    }

    # 5. Grammar engine: xgrammar
    xgrammar_clean = xgrammar_repo[:-4] if xgrammar_repo.endswith(".git") else xgrammar_repo
    xgrammar_component: dict[str, Any] = {
        "bom-ref": "lib:xgrammar",
        "type": "library",
        "group": "mlc-ai",
        "name": "xgrammar",
        "version": f"{xgrammar_tag}+{xgrammar_ref[:12]}",
        "purl": f"pkg:github/mlc-ai/xgrammar@{xgrammar_ref}",
        "description": "Structured output and required tool-call grammar engine compiled into libtfgrammar.so.",
        "licenses": [{"license": {"id": "Apache-2.0"}}],
        "externalReferences": [
            {"type": "vcs", "url": f"{xgrammar_clean}/tree/{xgrammar_ref}"},
        ],
        "properties": [
            {"name": "vcs:tag", "value": xgrammar_tag},
            {"name": "vcs:commit", "value": xgrammar_ref},
        ],
    }

    # 6. Build toolchain: Zig
    zig_archive = f"zig-aarch64-linux-{zig_version}.tar.xz"
    zig_component: dict[str, Any] = {
        "bom-ref": "tool:zig",
        "type": "application",
        "name": "zig",
        "version": zig_version,
        "purl": f"pkg:generic/zig@{zig_version}?arch=aarch64&os=linux",
        "scope": "optional",
        "description": "Zig compiler toolchain (build-stage only; not shipped in runtime image).",
        "licenses": [{"license": {"id": "MIT"}}],
        "hashes": [{"alg": "SHA-256", "content": zig_sha}],
        "externalReferences": [
            {
                "type": "distribution",
                "url": f"https://ziglang.org/download/{zig_version}/{zig_archive}",
                "hashes": [{"alg": "SHA-256", "content": zig_sha}],
            }
        ],
        "properties": [{"name": "build:stage_only", "value": "true"}],
    }

    # 7. Native vision codecs: libjpeg-turbo and libwebp
    jpeg_component: dict[str, Any] = {
        "bom-ref": "lib:libjpeg-turbo",
        "type": "library",
        "group": "libjpeg-turbo",
        "name": "libjpeg-turbo",
        "version": jpeg_version,
        "purl": f"pkg:github/libjpeg-turbo/libjpeg-turbo@{jpeg_version}",
        "description": "Shared libturbojpeg.so.0 decoder built from pinned source tarball.",
        "licenses": [{"expression": "IJG AND BSD-3-Clause AND Zlib"}],
        "hashes": [{"alg": "SHA-256", "content": jpeg_sha}],
        "externalReferences": [
            {
                "type": "source-distribution",
                "url": f"https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/{jpeg_version}/libjpeg-turbo-{jpeg_version}.tar.gz",
                "hashes": [{"alg": "SHA-256", "content": jpeg_sha}],
            }
        ],
    }

    webp_component: dict[str, Any] = {
        "bom-ref": "lib:libwebp",
        "type": "library",
        "group": "webmproject",
        "name": "libwebp",
        "version": webp_version,
        "purl": f"pkg:generic/libwebp@{webp_version}",
        "description": "Shared libwebpdecoder.so.3 decoder built from pinned source tarball.",
        "licenses": [{"license": {"id": "BSD-3-Clause"}}],
        "hashes": [{"alg": "SHA-256", "content": webp_sha}],
        "externalReferences": [
            {
                "type": "source-distribution",
                "url": f"https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-{webp_version}.tar.gz",
                "hashes": [{"alg": "SHA-256", "content": webp_sha}],
            }
        ],
    }

    # 8. Redistributable NVIDIA CUDA cuBLASLt runtime library (Attachment A)
    cublaslt_component: dict[str, Any] = {
        "bom-ref": "lib:nvidia-libcublaslt",
        "type": "library",
        "group": "nvidia",
        "name": "libcublasLt.so.13",
        "version": "13.6.0.2",
        "purl": "pkg:generic/nvidia/libcublasLt.so.13@13.6.0.2?arch=aarch64&os=linux",
        "description": "NVIDIA cuBLASLt shared library (libcublasLt.so.13.6.0.2, dlopen'd when VISION=1), staged as an immutable layer from the pinned CUDA builder with /usr/share/doc/nvidia-cuda-eula/copyright under NVIDIA CUDA Toolkit EULA v13.5 Attachment A.",
        "licenses": [
            {
                "license": {
                    "name": "NVIDIA CUDA Toolkit EULA v13.5 (Attachment A Redistributable Code)",
                    "url": "https://docs.nvidia.com/cuda/eula/index.html",
                }
            }
        ],
        "externalReferences": [
            {
                "type": "license",
                "url": "https://docs.nvidia.com/cuda/eula/index.html",
                "comment": "NVIDIA Software License Agreement / CUDA Toolkit EULA v13.5 Attachment A",
            }
        ],
        "properties": [
            {"name": "cuda:eula_attachment", "value": "CUDA Toolkit EULA v13.5 Attachment A"},
            {"name": "cuda:soname", "value": "libcublasLt.so.13"},
            {"name": "cuda:eula_notice_path", "value": "/usr/share/doc/nvidia-cuda-eula/copyright"},
            {"name": "runtime:required_when", "value": "VISION=1"},
        ],
    }

    # 9. Builder base container image (pinned by digest, build-stage only)
    base_tag_q = f"&tag={base_img['tag']}" if base_img["tag"] else ""
    base_image_component: dict[str, Any] = {
        "bom-ref": "container:base-image",
        "type": "container",
        "group": base_img["group"],
        "name": base_img["name"],
        "version": f"{base_img['tag']}@sha256:{base_img['digest']}" if base_img["tag"] else f"sha256:{base_img['digest']}",
        "purl": f"pkg:oci/{base_img['name']}@sha256:{base_img['digest']}?repository_url={base_img['repo_full']}{base_tag_q}",
        "scope": "optional",
        "description": "Digest-pinned NVIDIA PyTorch/CUDA builder container image declared in scripts/config.sh (build/codecs/cuda_runtime stages only; not shipped as the final runtime base).",
        "licenses": [{"license": {"name": "NVIDIA Deep Learning Container License"}}],
        "hashes": [{"alg": "SHA-256", "content": base_img["digest"]}],
        "properties": [
            {"name": "oci:reference", "value": base_img["full"]},
            {"name": "oci:digest", "value": f"sha256:{base_img['digest']}"},
            {"name": "container:role", "value": "builder-base"},
            {"name": "build:stage_only", "value": "true"},
        ],
    }

    # 10. Runtime base container image (Chainguard glibc-dynamic, zero-shell, 0-CVE, pinned by digest)
    rt_tag_q = f"&tag={runtime_img['tag']}" if runtime_img["tag"] else ""
    runtime_image_component: dict[str, Any] = {
        "bom-ref": "container:runtime-base-image",
        "type": "container",
        "group": runtime_img["group"],
        "name": runtime_img["name"],
        "version": f"{runtime_img['tag']}@sha256:{runtime_img['digest']}" if runtime_img["tag"] else f"sha256:{runtime_img['digest']}",
        "purl": f"pkg:oci/{runtime_img['name']}@sha256:{runtime_img['digest']}?repository_url={runtime_img['repo_full']}{rt_tag_q}",
        "description": "Digest-pinned zero-shell Chainguard glibc-dynamic linux/arm64 runtime base image (0 CVEs, ~10.28 MB base layer).",
        "licenses": [{"license": {"id": "Apache-2.0"}}],
        "hashes": [{"alg": "SHA-256", "content": runtime_img["digest"]}],
        "externalReferences": [
            {
                "type": "distribution",
                "url": "https://images.chainguard.dev/directory/image/glibc-dynamic/overview",
                "comment": "Chainguard glibc-dynamic distroless base image",
            }
        ],
        "properties": [
            {"name": "oci:reference", "value": runtime_img["full"]},
            {"name": "oci:digest", "value": f"sha256:{runtime_img['digest']}"},
            {"name": "container:role", "value": "runtime-base"},
            {"name": "container:zero_shell", "value": "true"},
            {"name": "container:architecture", "value": "linux/arm64"},
        ],
    }

    # 11. Published Hugging Face Xet OCI container repository
    hf_parts = hf_container_repo.split("/")
    hf_repo_name = hf_parts[-1]
    hf_repo_group = "/".join(hf_parts[:-1]) if len(hf_parts) > 1 else ""
    hf_container_component: dict[str, Any] = {
        "bom-ref": "container:hf-xet-image",
        "type": "container",
        "group": hf_repo_group,
        "name": hf_repo_name,
        "version": version,
        "purl": f"pkg:oci/{hf_repo_name}@{version}?repository_url={hf_container_repo}",
        "description": "3-layer Xet-friendly 786.7 MB zero-CVE Chainguard runtime OCI container published to Hugging Face Container Registry (uncompressed OCI layers for Xet chunk deduplication).",
        "licenses": [{"license": {"id": "Apache-2.0"}}],
        "externalReferences": [
            {
                "type": "distribution",
                "url": f"https://{hf_container_repo}",
                "comment": "Hugging Face Xet OCI container registry repository",
            }
        ],
        "properties": [
            {"name": "oci:repository", "value": hf_container_repo},
            {"name": "oci:storage_backend", "value": "huggingface-xet"},
            {"name": "oci:layer_layout", "value": "3-layer (chainguard-glibc-dynamic + libcublasLt + tensorfold-native)"},
            {"name": "oci:runtime_base", "value": runtime_img["full"]},
        ],
    }

    root_ref = f"recipe:{REPO_GROUP}/{REPO_NAME}@{version}"
    bom_core: dict[str, Any] = {
        "$schema": "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "metadata": {
            "timestamp": timestamp,
            "tools": {
                "components": [
                    {
                        "bom-ref": f"tool:{TOOL_NAME}@{TOOL_VERSION}",
                        "type": "application",
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "description": "Zero-dependency Python stdlib CycloneDX 1.6 Recipe + AI-BOM generator",
                    }
                ]
            },
            "component": {
                "bom-ref": root_ref,
                "type": "application",
                "group": REPO_GROUP,
                "name": REPO_NAME,
                "version": version,
                "purl": f"pkg:github/{REPO_GROUP}/{REPO_NAME}@{version}",
                "description": "DGX Spark (GB10 sm_121) serving recipe for Qwen4-35B-A3B-FP8 (1207 embedded MTP) + BF16 n-gram PLE (+ opt-in DFlash2 fallback) on patched TensorFold.",
                "licenses": [{"license": {"id": "Apache-2.0"}}],
                "externalReferences": [
                    {"type": "vcs", "url": REPO_URL},
                    {
                        "type": "distribution",
                        "url": f"https://{hf_container_repo}",
                        "comment": "Published Hugging Face Xet OCI container repository",
                    },
                ],
                "properties": [
                    {"name": "recipe:target_hardware", "value": "NVIDIA DGX Spark (GB10 sm_121 aarch64)"},
                    {"name": "recipe:expected_patches", "value": str(expected_patches)},
                    {"name": "recipe:hf_container_repo", "value": hf_container_repo},
                    {"name": "recipe:runtime_base_image", "value": runtime_img["full"]},
                ],
            },
        },
        "components": [
            target_model_component,
            bf16_model_component,
            drafter_model_component,
            tensorfold_component,
            xgrammar_component,
            zig_component,
            jpeg_component,
            webp_component,
            cublaslt_component,
            base_image_component,
            runtime_image_component,
            hf_container_component,
        ],
        "dependencies": [
            {
                "ref": root_ref,
                "dependsOn": [
                    "model:qwen4-35b-a3b-fp8",
                    "model:qwen4-35b-a3b-bf16-ngram-ple",
                    "model:qwen4-35b-a3b-dflash2",
                    "engine:tensorfold",
                    "container:hf-xet-image",
                    "container:runtime-base-image",
                    "container:base-image",
                ],
            },
            {
                "ref": "container:hf-xet-image",
                "dependsOn": [
                    "container:runtime-base-image",
                    "engine:tensorfold",
                    "lib:nvidia-libcublaslt",
                ],
            },
            {
                "ref": "engine:tensorfold",
                "dependsOn": [
                    "lib:xgrammar",
                    "lib:libjpeg-turbo",
                    "lib:libwebp",
                    "lib:nvidia-libcublaslt",
                    "tool:zig",
                ],
            },
            {"ref": "model:qwen4-35b-a3b-fp8", "dependsOn": []},
            {"ref": "model:qwen4-35b-a3b-bf16-ngram-ple", "dependsOn": []},
            {"ref": "model:qwen4-35b-a3b-dflash2", "dependsOn": []},
            {"ref": "lib:xgrammar", "dependsOn": []},
            {"ref": "lib:libjpeg-turbo", "dependsOn": []},
            {"ref": "lib:libwebp", "dependsOn": []},
            {"ref": "lib:nvidia-libcublaslt", "dependsOn": []},
            {"ref": "tool:zig", "dependsOn": []},
            {"ref": "container:base-image", "dependsOn": []},
            {"ref": "container:runtime-base-image", "dependsOn": []},
        ],
    }

    if serial_number:
        resolved_serial = serial_number
    elif deterministic:
        canonical = json.dumps(bom_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        resolved_serial = f"urn:uuid:{uuid.uuid5(BOM_UUID_NAMESPACE, canonical.decode('utf-8'))}"
    else:
        resolved_serial = f"urn:uuid:{uuid.uuid4()}"

    return {
        "$schema": bom_core["$schema"],
        "bomFormat": bom_core["bomFormat"],
        "specVersion": bom_core["specVersion"],
        "serialNumber": resolved_serial,
        "version": bom_core["version"],
        "metadata": bom_core["metadata"],
        "components": bom_core["components"],
        "dependencies": bom_core["dependencies"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate CycloneDX 1.6 Recipe + AI-BOM JSON.")
    ap.add_argument("--repo-root", type=pathlib.Path, default=pathlib.Path("."), help="Path to recipe repository root")
    ap.add_argument("-o", "--output", type=pathlib.Path, help="Output JSON file path (default: stdout)")
    ap.add_argument("--version", dest="version", help="Override recipe version/tag (e.g. v1.1.0)")
    ap.add_argument("--timestamp", help="Override ISO-8601 UTC timestamp (e.g. 2026-12-06T00:00:00Z)")
    ap.add_argument("--serial-number", help="Override CycloneDX urn:uuid serialNumber")
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="Produce byte-reproducible output (UUIDv5 serialNumber + fixed/commit timestamp)",
    )
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve()
    version = detect_version(repo_root, args.version)
    timestamp = detect_timestamp(repo_root, args.timestamp, args.deterministic)
    bom = build_aibom(repo_root, version, timestamp, args.serial_number, args.deterministic)
    rendered = json.dumps(bom, indent=2, ensure_ascii=False) + "\n"

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
