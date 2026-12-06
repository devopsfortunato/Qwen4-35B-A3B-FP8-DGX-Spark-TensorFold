# Contributing

Contributions are welcome! This repository uses `pre-commit`, Gitleaks secret scanning,
shell/Python static checks, and Conventional Commits to keep the DGX Spark recipe
reproducible and safe to run.

## Local Setup

Install [`pre-commit`](https://pre-commit.com/) and activate both the `pre-commit`
and `commit-msg` hooks:

```bash
pip install pre-commit
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Run the full hook suite across the repository at any time:

```bash
pre-commit run --all-files
```

## Conventional Commits

All commit messages and pull request titles must follow
[Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>[optional scope][optional !]: <description>
```

Allowed types:

| Type | Purpose |
| --- | --- |
| `feat` | New feature, serving preset, or model capability |
| `perf` | Performance or memory optimization |
| `fix` | Bug fix or reliability/safety correction |
| `docs` | Documentation or benchmark chart updates |
| `ci` | GitHub Actions workflows, pre-commit, or release automation |
| `build` | Docker image, Zig/CUDA build flags, or dependency pins |
| `refactor` | Code restructuring with no behavior change |
| `test` | Verification scripts or test-case updates under `tools/` |
| `chore` | Routine maintenance |
| `style` | Formatting-only changes |
| `ops` | Operational/deployment script ergonomics |
| `revert` | Reverts a previous commit |

Examples:

```text
feat(presets): add PRESET=512k for multi-session coding agents
perf(ple): stream BF16 ngram embeddings via zero-copy pread
fix(start): check bind-address overlap before stopping live server
ci(release): gate tag publishing on gitleaks and static checks
docs(readme): refresh BF16 n-gram benchmark table
```

## Repository Conventions

- **Line endings:** Strict LF (`\n`) is enforced by `.gitattributes` on all shell scripts,
  patches, Python tools, YAML, TOML, JSON, and Markdown files.
- **Executable bits:** Keep executable mode (`chmod +x`) on `start.sh`, `stop.sh`, and
  `scripts/*.sh`.
- **Engine patches (`patches/*.patch`):** Must remain numbered sequentially (`0001-`..`00NN-`)
  with LF line endings and untouched diff whitespace. `.pre-commit-config.yaml` explicitly
  excludes `patches/*.patch` from whitespace and EOF fixers so `git apply` is never broken.
- **Secrets:** Never commit tokens, API keys, `.env` files, or private host details.
  Pinned Hugging Face commit SHAs and SHA-256 weight manifests live in `scripts/config.sh`
  and are allowlisted narrowly in `.gitleaks.toml`.

## Running Local Checks Manually

```bash
# Shell syntax
for f in start.sh stop.sh scripts/*.sh; do bash -n "$f"; done

# ShellCheck (matches CI)
shellcheck -x start.sh stop.sh scripts/fetch.sh scripts/prepare.sh
shellcheck -s bash -e SC2034 scripts/banner.sh scripts/config.sh

# Python syntax
python3 -m py_compile tools/*.py

# Secret scan (requires gitleaks CLI)
gitleaks git --config .gitleaks.toml --redact --verbose
```

## Releases

Releases are published by pushing an annotated semantic version tag (`vX.Y.Z` or
prerelease `vX.Y.Z-rc.1`) after updating `CHANGELOG.md`:

```bash
git tag -a v1.0.0 -m "Release v1.0.0"
git push origin v1.0.0
```

`.github/workflows/release.yml` re-runs the full CI gate before generating structured
release notes, a source tarball, and `SHA256SUMS.txt`.
