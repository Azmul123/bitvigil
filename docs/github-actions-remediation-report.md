# BitVigil — GitHub Actions Remediation Report

**Date:** 2026-12-27  
**Repository:** https://github.com/Azmul123/bitvigil  
**Base commit:** `34fe051d8da3ca595ccc4079866c5f8c8cf78dfb` (`main`)

---

## 1. Summary

Two classes of GitHub Actions failures were identified on `main` and its initial Dependabot pull requests:

1. **Python Security Audit (`Security Audit` run `52096617010`):** Failed `pip-audit` with exit code `1` due to `setuptools 78.1.0` (3 advisories / 5 rows) plus the known unpatched `pillow 13.0.0` advisory (`CVE-2026-137940`). `torch 2.16.0+cpu` and `torchvision 0.29.2+cpu` were skipped because PyTorch's local `+cpu` versions are not published on PyPI.
2. **Studio npm dependency conflict (Dependabot PR #4 and PR #8):** Failed `npm ci` with `ERESOLVE` because `@vitejs/plugin-react@4.7.0` requires `vite` up to `7.x`, whereas PR #8 bumped `vite` to `8.4.6` alone and PR #4 bumped `@vitejs/plugin-react` to `6.4.0` (requiring `vite@^8.0.0`) alone.

Note that the baseline `CI` workflow run `52096617002` on `main` (`34fe051`) had already passed all four jobs (`Studio TypeScript & Vite build`, `Python 3.11 (ubuntu-latest)`, `Python 3.12 (ubuntu-latest)`, `Python 3.12 (windows-latest)`).

---

## 2. Root Causes

### 2.1 Failure 1 — `setuptools 78.1.0` in GitHub Actions `pip-audit`

The raw install log from `Security Audit` run `52096617010` proved why CI installed `setuptools 78.1.0` even though `pyproject.toml` already declared `[build-system] requires = ["setuptools>=84.1.0", "wheel"]`:

```text
Looking in indexes: https://download.pytorch.org/whl/cpu
...
Collecting setuptools>=77.0.3 (from torch)
  Downloading setuptools-78.1.0-py3-none-any.whl.metadata (6.6 kB)
```

- `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision` replaces PyPI with PyTorch's CPU wheel index.
- PyTorch's CPU wheel index serves `setuptools 78.1.0` to satisfy `torch`'s runtime dependency `setuptools>=77.0.3`.
- `pyproject.toml`'s `[build-system]` constraint only applies inside pip's isolated *build* environment when building `bitvigil`; it does **not** upgrade the runtime `setuptools` installed in the runner environment scanned by `pip-audit`.
- Previously, `.github/workflows/security.yml` only upgraded `pip` (`python -m pip install --upgrade pip`), never `setuptools`.

Reported advisories in `52096617010` (before fix):

| Package | Version | Advisory | Fix Version |
| --- | --- | --- | --- |
| `pillow` | `13.0.0` | `CVE-2026-137940` | *(none available on PyPI)* |
| `setuptools` | `78.1.0` | `PYSEC-2025-49` (×2) | `78.1.1` |
| `setuptools` | `78.1.0` | `PYSEC-2026-3447` (×2) | `83.0.0` |
| `setuptools` | `78.1.0` | `GHSA-xmj3-9gf7-h52w` | `84.1.0` |

### 2.2 Failure 2 — Studio `vite` / `@vitejs/plugin-react` Peer Conflict

- PR #8 (`52096754047` / `52096754112`) bumped `vite` from `6.4.6` to `8.4.6` while keeping `@vitejs/plugin-react@4.7.0`, which declares `peer vite@"^4.2.0 || ^5.0.0 || ^6.0.0 || ^7.0.0"`.
- PR #4 (`52096715019` / `52096714957`) bumped `@vitejs/plugin-react` from `4.7.0` to `6.4.0` while keeping `vite@6.4.6`, whereas `@vitejs/plugin-react@6.4.0` declares `peer vite@"^8.0.0"`.

Both failed `npm ci` with `ERESOLVE` because Dependabot updates each package in an isolated PR.

---

## 3. Files Changed and Fixes Applied

| File | Change |
| --- | --- |
| `.github/workflows/security.yml` | Added `python -m pip install --upgrade "setuptools>=84.1.0"` right after installing PyTorch CPU wheels, plus `python -m pip show setuptools pillow torch torchvision`. Split auditing into: (1) an unfiltered `pip-audit --skip-editable` report step that prints all findings to stdout, writes `pip-audit-report.json`, appends the unfiltered table + exception + coverage limits to `$GITHUB_STEP_SUMMARY`, and emits a `::warning::` annotation if `CVE-2026-137940` is present (or `::notice::` if resolved); and (2) a strictly scoped policy gate running `pip-audit --skip-editable --ignore-vuln CVE-2026-137940`. |
| `.github/workflows/ci.yml` | Added `python -m pip install --upgrade "setuptools>=84.1.0"` and `python -m pip show setuptools` right after installing PyTorch CPU wheels across all matrix jobs (`ubuntu-latest` 3.11/3.12, `windows-latest` 3.12) so CI never runs with vulnerable `setuptools 78.1.0`. |
| `apps/studio/package.json` | Upgraded `vite` from `^6.0.0` to `^8.4.6` and `@vitejs/plugin-react` from `^4.3.4` to `^6.4.0` together. Kept `react` (`^19.0.0`), `react-dom` (`^19.0.0`), `@types/react` (`^19.0.0`), `@types/react-dom` (`^19.0.0`), and `typescript` (`^5.7.2`) unchanged. |
| `apps/studio/package-lock.json` | Regenerated cleanly via `npm install` with strict peer resolution (no `--force` or `--legacy-peer-deps`), verified with `npm ci`. |
| `docs/github-actions-remediation-report.md` | This report. |

---

## 4. Exact Dependency Versions Selected and Compatibility Evidence

### 4.1 Python

- `setuptools`: `84.2.1` (latest on PyPI as of 2026-12-27; resolves `PYSEC-2025-49`, `PYSEC-2026-3447`, and `GHSA-xmj3-9gf7-h52w`). Enforced with `"setuptools>=84.1.0"` in both `pyproject.toml` `[build-system]` and GitHub Actions workflows.
- `pillow`: `13.0.0` (verified latest on PyPI via `pip index versions pillow`; no patched version exists yet for `CVE-2026-137940`).
- `torch`: `2.16.0+cpu` and `torchvision`: `0.29.2+cpu` (from `https://download.pytorch.org/whl/cpu`; unchanged).

### 4.2 Studio (`apps/studio`)

Direct npm registry verification (`npm view`):

- `vite@8.4.6`: latest stable; `engines.node`: `^20.19.0 || >=22.12.0` (all optional peers satisfied or unused).
- `@vitejs/plugin-react@6.4.0`: latest stable; `peerDependencies.vite`: `^8.0.0` (all other peers marked `optional: true`); `engines.node`: `^20.19.0 || >=22.12.0`.
- CI runs Node.js `22`; local verification ran Node.js `v24.20.0`.
- Installed versions verified via `npm ls --depth=0`:
  - `@vitejs/plugin-react@6.4.0`
  - `vite@8.4.6`
  - `react@19.3.1`
  - `react-dom@19.3.1`
  - `typescript@5.9.3`

---

## 5. Local Validation Commands and Actual Results

| Check | Command | Actual Result |
| --- | --- | --- |
| Workflow YAML syntax | `python -c "import yaml, pathlib; ..."` | `YAML_OK` (exit `0`) |
| Lint | `ruff check src tests examples\quickstart\sdk_demo.py` | `All checks passed!` (exit `0`) |
| Format | `ruff format --check src tests examples\quickstart\sdk_demo.py` | `85 files already formatted` (exit `0`) |
| Type check | `mypy src\bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Dependency consistency | `python -m pip check` | `No broken requirements found.` (exit `0`) |
| Full test suite | `pytest` | `98 passed in 50.48s` (0 warnings, exit `0`) |
| Perf smoke tests | `pytest -m perf` | `3 passed, 95 deselected in 14.12s` (exit `0`) |
| `pip-audit` (unfiltered) | `pip-audit --skip-editable --format columns` | **Exit `1`**: `Found 1 known vulnerability in 1 package` (`pillow 13.0.0`, `CVE-2026-137940`); skipped `bitvigil` (editable), `torch (2.16.0+cpu)`, `torchvision (0.29.2+cpu)` |
| `pip-audit` (policy gate) | `pip-audit --skip-editable --ignore-vuln CVE-2026-137940` | **Exit `0`**: `No known vulnerabilities found, 1 ignored`; skipped `bitvigil`, `torch (2.16.0+cpu)`, `torchvision (0.29.2+cpu)` |
| Studio lockfile regeneration | `npm.cmd install` (strict peers) | Exit `0`: `added 7 packages, removed 52 packages, changed 3 packages, and audited 25 packages in 17s`, `found 0 vulnerabilities` |
| Studio clean install | `npm.cmd ci` | Exit `0`: `added 24 packages, and audited 25 packages in 5s`, `found 0 vulnerabilities` |
| Studio typecheck | `npm.cmd run typecheck` | Exit `0`: `tsc --noEmit` clean |
| Studio production build | `npm.cmd run build` | Exit `0`: `vite v8.4.6`, `17 modules transformed`, `dist/assets/index-BWhSU-wo.js 225.56 kB │ gzip: 70.59 kB`, built in `464ms` |
| Studio production npm audit | `npm.cmd audit --omit=dev` | Exit `0`: `found 0 vulnerabilities` |
| Wheel & sdist build | `python -m build --outdir dist/` | Exit `0`: isolated build used `setuptools==84.2.1`, `wheel==0.48.0`; built `bitvigil-0.1.0.dev0-py3-none-any.whl` (`117,051` B) and `bitvigil-0.1.0.dev0.tar.gz` (`207,255` B) |

---

## 6. Remaining Vulnerabilities and Audit Limitations

BitVigil does **not** have zero vulnerabilities. The following remain explicitly visible in CI logs, `$GITHUB_STEP_SUMMARY`, and documentation:

1. **Unpatched upstream advisory — `pillow 13.0.0`, `CVE-2026-137940`:**
   - **Fix version:** None available on PyPI as of 2026-12-27 (`INSTALLED: 13.0.0`, `LATEST: 13.0.0`).
   - **Temporary exception scope:** Applied **only** to `CVE-2026-137940` in the `Security Audit` policy gate step via `--ignore-vuln CVE-2026-137940`. Every other advisory (including any regression in `setuptools`) fails CI immediately.
   - **Exposure assessment:** BitVigil does not invoke `PIL.ImageMath` (previously verified 0 occurrences in `src/`, `tests/`, `torchvision`, and `reportlab`).
   - **Review condition:** Remove `--ignore-vuln CVE-2026-137940` immediately once Pillow releases a patched version; re-checked automatically by the weekly Monday `06:00 UTC` schedule and flagged by a `::notice::` annotation once `CVE-2026-137940` disappears from unfiltered JSON output.
2. **Skipped local `+cpu` packages — `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`:**
   - `pip-audit` skips both packages because `+cpu` local version tags from `https://download.pytorch.org/whl/cpu` do not exist on PyPI. They must continue to be monitored against upstream PyTorch and torchvision advisories manually.
3. **Skipped editable local package — `bitvigil (0.1.0.dev0)`:**
   - Intentionally excluded with `--skip-editable` because it is the repository under test, not a published PyPI distribution.

---

## 7. Open Dependabot PRs Requiring Manual Review

No Dependabot PRs were merged or closed automatically.

| PR | Title | Status After This Fix | Recommended Manual Action |
| --- | --- | --- | --- |
| [#8](https://github.com/Azmul123/bitvigil/pull/8) | `Bump vite from 6.4.6 to 8.4.6 in /apps/studio` | **Obsolete** — superseded by coordinated `vite@^8.4.6` + `@vitejs/plugin-react@^6.4.0` upgrade on `main`. | Close manually (or let Dependabot auto-close after re-check). |
| [#4](https://github.com/Azmul123/bitvigil/pull/4) | `Bump @vitejs/plugin-react from 4.7.0 to 6.4.0 in /apps/studio` | **Obsolete** — superseded by coordinated `vite@^8.4.6` + `@vitejs/plugin-react@^6.4.0` upgrade on `main`. | Close manually (or let Dependabot auto-close after re-check). |
| [#7](https://github.com/Azmul123/bitvigil/pull/7) | `Update reportlab requirement from <5.0,>=4.0 to >=4.0,<6.0` | **Needs review** — `CI` passed; only failed `pip-audit` due to pre-existing `main` issue. | Rebase / `@dependabot rebase` after this push, then review optional extra upper bound. |
| [#6](https://github.com/Azmul123/bitvigil/pull/6) | `Bump typescript from 5.9.3 to 7.1.2 in /apps/studio` | **Needs review** — `CI` passed; only failed `pip-audit`. Major TS bump (5.9 → 7.1) kept separate from Vite upgrade. | Rebase and review TS 7.x compatibility with `vite@8.4.6` before deciding. |
| [#5](https://github.com/Azmul123/bitvigil/pull/5) | `Update mypy requirement from <2.0,>=1.10 to >=1.10,<3.0` | **Needs review** — `CI` passed; only failed `pip-audit`. | Rebase and verify strict `mypy` passes on any new major version before merging. |
| [#3](https://github.com/Azmul123/bitvigil/pull/3) | `Bump actions/setup-python from 5 to 7` | **Needs review** — `CI` passed; only failed `pip-audit`. | Rebase onto updated workflows (will touch modified `ci.yml`/`security.yml`) and review major action release notes. |
| [#2](https://github.com/Azmul123/bitvigil/pull/2) | `Bump actions/checkout from 4 to 7` | **Needs review** — `CI` passed; only failed `pip-audit`. | Rebase onto updated workflows and review major action release notes. |
| [#1](https://github.com/Azmul123/bitvigil/pull/1) | `Bump actions/setup-node from 4 to 7` | **Needs review** — `CI` passed; only failed `pip-audit`. | Rebase onto updated workflows and review major action release notes. |

---

## 8. Post-Push GitHub Actions Verification

Verified live on `main` commit `c42c98d2fc2e78082dd329ddbfd3866009f77760`:

| Workflow | Run ID | Status | Conclusion | Jobs |
| --- | --- | --- | --- | --- |
| [Security Audit](https://github.com/Azmul123/bitvigil/actions/runs/52098059783) | `52098059783` | `completed` | `success` | `Python dependency audit (pip-audit)`: `success`; `Studio npm production audit`: `success` |
| [CI](https://github.com/Azmul123/bitvigil/actions/runs/52098059791) | `52098059791` | `completed` | `success` | `Studio TypeScript & Vite build`: `success`; `Python 3.11 (ubuntu-latest)`: `success`; `Python 3.12 (ubuntu-latest)`: `success`; `Python 3.12 (windows-latest)`: `success` |

Key verified log excerpts from `Security Audit` run `52098059783`:

- `pip show setuptools` reported `Version: 84.2.1` (all three `setuptools 78.1.0` advisories resolved in CI).
- Unfiltered `pip-audit --skip-editable --format columns` printed `Found 1 known vulnerability in 1 package` (`pillow 13.0.0`, `CVE-2026-137940`) plus skip notices for `torch (2.16.0+cpu)` and `torchvision (0.29.2+cpu)`.
- GitHub Actions emitted `##[warning]pillow 13.0.0 CVE-2026-137940 remains open with no upstream fix; temporarily excepted in policy gate only. See job summary.`
- Policy gate `pip-audit --skip-editable --ignore-vuln CVE-2026-137940` printed `No known vulnerabilities found, 1 ignored` (with the same `torch`/`torchvision` skip notices) and exited `0`.
- Non-blocking GitHub runner annotation noted that `actions/checkout@v4`, `actions/setup-python@v5`, and `actions/setup-node@v4` target Node.js 20 and are being forced onto Node.js 24 (tracked by open Dependabot PRs #1, #2, and #3).
