#!/usr/bin/env python3
"""Run MiaAI-Lab/local-coding-eval against the served OpenAI-compatible model (Python stdlib only).

Clones or updates https://github.com/MiaAI-Lab/local-coding-eval at a pinned commit (default 80e940c),
builds the isolated grading sandbox image `bench-runner:latest` natively on the host architecture when
missing, optionally runs `harness.py --self-check`, executes the Core 6 (or custom `--tasks`) coding
evaluation suite, and prints a per-task + aggregate summary table.

Architecture note:
  `bench-runner:latest` builds natively on both `aarch64` (NVIDIA DGX Spark) and `x86_64` from
  `node:22-slim`. Upstream's SWE-bench Pro V2 `HARD-51` containers are `x86_64`-only, so Suite 12
  Core 6 is the default on `aarch64` DGX Spark.

Usage:
  python3 tools/local_coding_eval.py --dry-run
  python3 tools/local_coding_eval.py --self-check
  python3 tools/local_coding_eval.py --arm qwen4_default_high --reasoning-effort high
  python3 tools/local_coding_eval.py --tasks suite12 --out-dir ./lce-results

Exit codes: 0 all tasks passed (or --dry-run succeeded), 1 one or more tasks failed,
2 could not run (git/docker/server/harness error).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import client  # noqa: E402

DEFAULT_REPO_URL = "https://github.com/MiaAI-Lab/local-coding-eval"
DEFAULT_REF = "80e940c"
DEFAULT_REPO_DIR = Path.home() / ".cache" / "qwen4-local-coding-eval"
RUNNER_IMAGE = "bench-runner:latest"

CORE6_TASKS = (
    "be_ledger_api",
    "be_dag_scheduler",
    "be_rbac_query",
    "fe_datagrid",
    "fe_optimistic_store",
    "ss_be_cron_parser",
)

SUITE12_TASKS = (
    "be_ledger_api",
    "be_dag_scheduler",
    "be_rbac_query",
    "fe_datagrid",
    "fe_optimistic_store",
    "fe_command_palette",
    "ss_be_cron_parser",
    "ss_be_lsm_kv",
    "ss_be_rate_limiter",
    "ss_fe_vdom_diff",
    "ss_fe_reactive_signals",
    "ss_fe_css_selector",
)


def _normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    return cleaned[:-3] if cleaned.endswith("/v1") else cleaned


def _format_cmd(cmd: list[str], *, redact_flag: str = "--api-key") -> str:
    shown: list[str] = []
    redact_next = False
    for tok in cmd:
        if redact_next:
            shown.append("<redacted>" if tok else "")
            redact_next = False
            continue
        if tok == redact_flag:
            shown.append(tok)
            redact_next = True
            continue
        shown.append(tok)
    return " ".join(shlex.quote(x) for x in shown)


def _resolve_tasks(raw: str) -> list[str]:
    spec = raw.strip()
    lower = spec.lower()
    if not spec or lower in ("core6", "core-6", "core"):
        return list(CORE6_TASKS)
    if lower in ("suite12", "suite-12", "all"):
        return list(SUITE12_TASKS)
    tasks = [t.strip() for t in spec.split(",") if t.strip()]
    if not tasks:
        raise client.ApiError(f"no tasks specified in --tasks={raw!r}")
    return tasks


def _sanitize_arm(model: str, effort: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model}_{effort}").strip("_")
    return slug or "qwen4_lce"


def _resolve_endpoint_and_model(args: argparse.Namespace) -> tuple[str, str, str]:
    base_root = _normalize_base_url(args.url) if args.url else client.API_URL
    client.API_URL = base_root
    openai_base = base_root + "/v1"

    api_key = args.api_key
    if api_key is None:
        api_key = os.environ.get("API_KEY") or os.environ.get("TENSORFOLD_API_KEY") or ""

    if args.model:
        model = args.model
    elif args.dry_run:
        env_model = os.environ.get("MODEL")
        if env_model:
            model = env_model
        else:
            try:
                model = client.model_id()
            except client.ApiError:
                model = "Qwen4-35B-A3B-FP8"
    else:
        model = client.model_id()

    return openai_base, model, api_key


def _run_checked(cmd: list[str], *, cwd: Path | None = None, step: str) -> None:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    except OSError as exc:
        raise client.ApiError(f"{step}: could not start {cmd[0]} ({exc})") from None
    if proc.returncode != 0:
        raise client.ApiError(f"{step} failed with exit code {proc.returncode}")


def _ensure_repo(repo_url: str, repo_dir: Path, ref: str, *, dry_run: bool, update: bool) -> None:
    git_dir = repo_dir / ".git"
    if dry_run:
        if not git_dir.is_dir():
            print("  " + _format_cmd(["git", "clone", repo_url, str(repo_dir)]))
        elif update:
            print("  " + _format_cmd(["git", "-C", str(repo_dir), "fetch", "--tags", "origin"]))
        print("  " + _format_cmd(["git", "-C", str(repo_dir), "checkout", "--detach", ref]))
        return

    if not shutil.which("git"):
        raise client.ApiError("git is not installed on PATH")

    if not git_dir.is_dir():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[lce] Cloning {repo_url} into {repo_dir} ...", flush=True)
        _run_checked(["git", "clone", repo_url, str(repo_dir)], step="git clone")
    else:
        has_ref = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
        if update or not has_ref:
            print(f"[lce] Fetching updates in {repo_dir} ...", flush=True)
            _run_checked(["git", "-C", str(repo_dir), "fetch", "--tags", "origin"], step="git fetch")

    head_sha = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    want_sha = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if not want_sha:
        raise client.ApiError(f"ref {ref!r} not found in {repo_dir}")
    if head_sha != want_sha:
        print(f"[lce] Checking out {ref} ({want_sha[:12]}) ...", flush=True)
        _run_checked(["git", "-C", str(repo_dir), "checkout", "--detach", want_sha], step="git checkout")


def _ensure_runner_image(repo_dir: Path, *, dry_run: bool, rebuild: bool) -> None:
    build_cmd = ["docker", "build", "-t", RUNNER_IMAGE, str(repo_dir / "runner")]
    if dry_run:
        if rebuild:
            print("  " + _format_cmd(build_cmd))
        else:
            print(f"  # if {RUNNER_IMAGE} is missing:")
            print("  " + _format_cmd(build_cmd))
        return

    if not shutil.which("docker"):
        raise client.ApiError("docker is not installed on PATH (required for isolated bench-runner sandbox)")

    exists = subprocess.run(
        ["docker", "image", "inspect", RUNNER_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0
    if rebuild or not exists:
        arch = platform.machine() or "unknown"
        print(f"[lce] Building {RUNNER_IMAGE} natively on {arch} ...", flush=True)
        _run_checked(build_cmd, step=f"docker build {RUNNER_IMAGE}")


def _load_latest_results(jsonl_path: Path, task_ids: list[str], start_lines: int) -> list[dict]:
    if not jsonl_path.is_file():
        return []
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recent = lines[start_lines:] if start_lines < len(lines) else lines
    by_task: dict[str, dict] = {}
    for ln in recent:
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        tid = row.get("task_id")
        if tid:
            by_task[tid] = row
    return [by_task[t] for t in task_ids if t in by_task]


def _print_summary(arm: str, rows: list[dict], requested: list[str], jsonl_path: Path) -> bool:
    print()
    print(f"=== local-coding-eval summary ({arm}) ===")
    if not rows:
        print(f"No task records found in {jsonl_path}")
        return False

    header = f"{'Task':<24} {'Kind':<10} {'Status':<6} {'Tests':>9} {'Turns':>6} {'TTFT(s)':>8} {'Wall(s)':>9} {'Comp Tok':>10}"
    print(header)
    print("-" * len(header))

    full_pass = 0
    sum_passed = 0
    sum_total = 0
    sum_wall = 0.0
    sum_ctok = 0

    for r in rows:
        tid = str(r.get("task_id", "?"))
        kind = f"{r.get('domain', '?')[:2]}/{r.get('kind', '?')[:6]}"
        ok = bool(r.get("passed"))
        if ok:
            full_pass += 1
        tp = int(r.get("tests_passed") or 0)
        tt = int(r.get("tests_total") or 0)
        sum_passed += tp
        sum_total += tt
        turns = int(r.get("turns") or 0)
        ttft = r.get("med_ttft_s")
        ttft_s = f"{ttft:.2f}" if isinstance(ttft, (int, float)) else "-"
        wall = float(r.get("wall_s") or 0.0)
        sum_wall += wall
        ctok = int(r.get("completion_tokens") or 0)
        sum_ctok += ctok
        status = "PASS" if ok else "FAIL"
        print(f"{tid:<24} {kind:<10} {status:<6} {f'{tp}/{tt}':>9} {turns:>6d} {ttft_s:>8} {wall:>9.1f} {ctok:>10,d}")

    print("-" * len(header))
    pct = (100.0 * sum_passed / sum_total) if sum_total > 0 else 0.0
    print(
        f"Aggregate: {full_pass}/{len(requested)} full pass · "
        f"{sum_passed}/{sum_total} hidden tests ({pct:.1f}%) · "
        f"{sum_wall:.1f} s ({sum_wall / 60.0:.1f} min) · "
        f"{sum_ctok:,d} completion tokens"
    )
    print(f"JSONL: {jsonl_path}")
    return full_pass == len(requested) and len(rows) == len(requested)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run MiaAI-Lab/local-coding-eval against the served model "
            "(defaults to Core 6 because HARD-51 containers are x86_64-only on aarch64 DGX Spark)."
        )
    )
    p.add_argument("--url", default="", help="Server base URL (default: API_URL or http://127.0.0.1:$PORT)")
    p.add_argument("--model", default="", help="Model id (default: auto-discovered from /v1/models)")
    p.add_argument("--api-key", default=None, help="Bearer token (default: API_KEY / TENSORFOLD_API_KEY)")
    p.add_argument("--repo-url", default=DEFAULT_REPO_URL, help=f"Upstream repo URL (default: {DEFAULT_REPO_URL})")
    p.add_argument("--ref", default=DEFAULT_REF, help=f"Git ref/commit to check out (default: {DEFAULT_REF})")
    p.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR, help=f"Local clone path (default: {DEFAULT_REPO_DIR})")
    p.add_argument("--update", action="store_true", help="Fetch origin before checking out --ref")
    p.add_argument("--rebuild-runner", action="store_true", help=f"Force rebuild of {RUNNER_IMAGE}")
    p.add_argument("--self-check", action="store_true", help="Run harness.py --self-check before evaluation")
    p.add_argument("--tasks", default="core6", help="Task preset (core6, suite12) or comma-separated task IDs (default: core6)")
    p.add_argument("--arm", default="", help="Arm label written to JSONL (default: derived from model + effort)")
    p.add_argument("--reasoning-effort", default="high", help="reasoning_effort passed to harness.py (default: high)")
    p.add_argument("--max-turns", type=int, default=25, help="Max agentic turns per task (default: 25)")
    p.add_argument("--out-dir", type=Path, default=None, help="Results output directory (default: <repo-dir>/results/qwen4)")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands without needing Docker or a live server")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    tasks = _resolve_tasks(args.tasks)
    repo_dir = args.repo_dir.expanduser().resolve()
    out_dir = (args.out_dir.expanduser().resolve() if args.out_dir else (repo_dir / "results" / "qwen4"))

    openai_base, model, api_key = _resolve_endpoint_and_model(args)
    arm = args.arm or _sanitize_arm(model, args.reasoning_effort)
    arch = platform.machine() or "unknown"

    harness_path = repo_dir / "harness.py"
    self_check_cmd = [sys.executable, str(harness_path), "--self-check"]
    eval_cmd = [
        sys.executable,
        str(harness_path),
        "--arm", arm,
        "--base-url", openai_base,
        "--api-key", api_key,
        "--model", model,
        "--out", str(out_dir),
        "--tasks", ",".join(tasks),
        "--max-turns", str(args.max_turns),
        "--reasoning-effort", args.reasoning_effort,
    ]

    if args.dry_run:
        print(f"[dry-run] local-coding-eval ({args.repo_url} @ {args.ref})")
        print(f"  host arch        : {arch} (bench-runner builds natively; HARD-51 is x86_64-only, so Core 6 is default on aarch64)")
        print(f"  endpoint         : {openai_base}")
        print(f"  model            : {model}")
        print(f"  arm              : {arm}")
        print(f"  reasoning_effort : {args.reasoning_effort}")
        print(f"  tasks ({len(tasks)})        : {', '.join(tasks)}")
        print(f"  repo_dir         : {repo_dir}")
        print(f"  out_dir          : {out_dir}")
        print("[dry-run] planned commands:")
        _ensure_repo(args.repo_url, repo_dir, args.ref, dry_run=True, update=args.update)
        _ensure_runner_image(repo_dir, dry_run=True, rebuild=args.rebuild_runner)
        if args.self_check:
            print("  " + _format_cmd(self_check_cmd))
        print("  " + _format_cmd(eval_cmd))
        return client.PASS

    print(
        f"[lce] host={arch} endpoint={openai_base} model={model} arm={arm} "
        f"effort={args.reasoning_effort} tasks={len(tasks)} ({','.join(tasks)})",
        flush=True,
    )
    if arch.lower() in ("aarch64", "arm64"):
        print("[lce] Note: bench-runner:latest builds natively on aarch64; HARD-51 is x86_64-only (Core 6 default).", flush=True)

    _ensure_repo(args.repo_url, repo_dir, args.ref, dry_run=False, update=args.update)
    if not harness_path.is_file():
        raise client.ApiError(f"harness.py not found in {repo_dir}")
    _ensure_runner_image(repo_dir, dry_run=False, rebuild=args.rebuild_runner)

    if args.self_check:
        print("[lce] Running harness.py --self-check ...", flush=True)
        _run_checked(self_check_cmd, cwd=repo_dir, step="harness --self-check")

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{arm}.jsonl"
    start_lines = (
        sum(1 for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        if jsonl_path.is_file()
        else 0
    )

    print(f"[lce] Running: {_format_cmd(eval_cmd)}", flush=True)
    _run_checked(eval_cmd, cwd=repo_dir, step="harness.py")

    rows = _load_latest_results(jsonl_path, tasks, start_lines)
    all_passed = _print_summary(arm, rows, tasks, jsonl_path)
    return client.PASS if all_passed else client.FAIL


if __name__ == "__main__":
    client.run(main)
