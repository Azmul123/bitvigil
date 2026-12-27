# BitVigil — Final Release Readiness Review

> **Review Date:** 27 December 2026 | **Version:** `bitvigil 0.1.0.dev0`
> **Scope:** Independent read-only final verification after Phases 0–12 (`WP-12.1`–`WP-12.6`), Scientific Remediation Batch A, Engineering Remediation Batch B, Engineering Remediation Batch C, and Dependency Security Remediation. **No source code, legal ownership details, author metadata, contact emails, or Git settings were modified during this review.**

## Final Verdict: **`BLOCKED`**

BitVigil's **engineering and scientific core is verified clean locally** (`98/98` tests passing with `0` warnings, `3/3` `@pytest.mark.perf` tests passing, `ruff` / `format` / `mypy` green across `58` source files, Studio builds cleanly with `0` npm production vulnerabilities, `9/9` `.bitvigil/` manifests with `68/68` SHA-256 hashes intact, all `8` API endpoints `200`, `setuptools` CVEs resolved, wheel & sdist clean with `0` secrets or forbidden files).

However, **public release remains `BLOCKED`** by:
1. **Legal / Governance blockers** (`LICENSE`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md` placeholders/missing emails).
2. **GitHub / CI blockers** (no Git `user.name`/`user.email`, no commits, no remote repository, CI & security workflows have never executed on GitHub Actions, missing `[project.urls]`).
3. **Minor release-hygiene docs** (`docs/implementation-plan.md` contains literal local developer paths included in the sdist; `README.md` retains two stale lines and omits open advisory/CPU-build notes).
4. **Open upstream advisory & audit limitations** (**zero vulnerabilities is NOT claimed** — `pillow 13.0.0` `CVE-2026-137940` has no upstream fix yet, and `torch 2.16.0+cpu` / `torchvision 0.29.2+cpu` are skipped by `pip-audit`).

---

## 1. Verified Completed Work & Prior Findings Matrix

| Finding / Area | Current Status | Verification Basis |
| :--- | :--- | :--- |
| Phases 0–11 & Phase 12 `WP-12.1`–`WP-12.6` | **Verified Complete Locally** | All modules present, `98 passed`, `9` manifests / `68` hashes intact |
| `F-SCI-01`..`F-SCI-10` (Batch A) | **Verified Fixed (No Regressions)** | `tests/scientific/test_scientific_remediation_batch_a.py` (`9/9` passed) |
| `F-ARCH-01`, `02`, `06` (Batch B) | **Verified Fixed (No Regressions)** | `MANIFEST.in` sdist `167` entries (`0` forbidden), zero-deps `--version` exit `0`, PDF XML escaping test passed |
| `F-SEC-02`, `03`, `04` (Batch B) | **Verified Fixed (No Regressions)** | `manifest.sha256` verification, non-loopback warning, `MetadataStore.close()` & containment checks (`5/5` Batch B tests passed) |
| `F-DOC-04` (Batch B) | **Verified Fixed** | `bitvigil doctor` prints Phases 1–11 + Phase 12 (`WP-12.1`–`WP-12.6`) local status |
| `F-SEC-05`, `06` (Batch C) | **Verified Fixed** | YAML (`1 MiB`) & weights (`2 GiB`) size guards + `--redact-paths` (`2/2` Batch C tests passed) |
| `F-SEC-07` (`pip-audit` workflow) | **Implemented & Executed** | `.github/workflows/security.yml` added; live scan ran (exit `1`, `1` open upstream advisory) |
| `F-ARCH-03` (`pyproject.toml`) | **Partially Fixed** | `Development Status :: 3 - Alpha`; `mypy` kept at `python_version = "3.12"` due to `numpy 2.5+` PEP 695 stubs; `[project.urls]` pending GitHub URL |
| `F-ARCH-04`, `05`, `07`, `08` (Batch C) | **Verified Fixed** | SDK forwarding, Studio `VITE_API_BASE_URL` + finite input guard, typed CSV Passport rows, CI `sdk_demo.py`/wheel/`perf`, `3/3` `@pytest.mark.perf` passed |
| `StarletteDeprecationWarning` | **Verified Resolved** | `httpx2` installed & declared in `dev` extra; **`98 passed` with `0` warnings** |
| `setuptools` CVEs (`PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w`) | **Verified Resolved** | Upgraded to `84.2.1`; `pyproject.toml` `[build-system]` requires `setuptools>=84.1.0`; absent from post-upgrade `pip-audit` |
| `WP-12.7` (Large LLMs, ONNX/TF, GPU FI, hosted portal) | **Explicitly Deferred** | Out of scope on CPU-only `7.67 GiB` host |

---

## 2. Exact Commands & Fresh Verification Results (27 December 2026)

| Check | Command | Actual Output |
| :--- | :--- | :--- |
| Lint | `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| Format | `ruff format --check src tests examples/quickstart/sdk_demo.py` | `85 files already formatted` (exit `0`) |
| Type check | `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Dependency consistency | `python -m pip check` | `No broken requirements found.` (exit `0`) |
| Python CVE scan | `pip-audit --skip-editable` | Exit `1` — **1 open advisory:** `pillow 13.0.0` (`CVE-2026-137940`); skipped: `bitvigil` (editable), `torch (2.16.0+cpu)`, `torchvision (0.29.2+cpu)` |
| Complete test suite | `pytest` | **`98 passed in 61.82s`** (exit `0`, **0 warnings**) |
| Perf tests separately | `pytest -m perf` | **`3 passed, 95 deselected in 32.41s`** (exit `0`) |
| Studio typecheck & build | `apps/studio`: `npm.cmd run typecheck` & `npm.cmd run build` | `dist/assets/index-BX8MqSOv.js` (`71.90 kB` gzip), `built in 3.64s` (exit `0`) |
| Studio npm prod audit | `apps/studio`: `npm.cmd audit --omit=dev` | `found 0 vulnerabilities` (exit `0`) |
| Wheel build | `setuptools.build_meta.build_wheel` | `bitvigil-0.1.0.dev0-py3-none-any.whl` (`115,854` B, `64` entries, `forbidden=[]`) |
| sdist build | `setuptools.build_meta.build_sdist` | `bitvigil-0.1.0.dev0.tar.gz` (`197,651` B, `167` entries, `forbidden=[]`, `SDIST_SECRET_HITS: []`) |
| Saved `.bitvigil/` integrity | Re-hash all `*manifest.sha256` | **`9` manifests, `68` files, `mismatches=0`** (excluded from package) |
| API routes (live `TestClient`) | All 8 routes (`/health`, `/models`, `/experiments`, `/{id}`, `/{id}/passport`, `/inspect-fp32`, `/inspect-int8`, `/validate`) | **All `200`** (`MetadataStore.close()` called cleanly) |
| Fresh venv (`fresh_venv_final`) | Zero-deps `--version`; with-deps `doctor`, `plugin list --json`, `benchmark list`, `campaign list`, SDK exports | `--version` exit `0`, `doctor` `Status: OK`, `SDK_EXPORTS: 9` (`BaselineConfig`, `CampaignConfig`, `Experiment`, `MissionProfile`, `__version__`, `build_passport`, `evaluate_release_gate`, `export_passport`, `run_campaign`) |
| Secret & local-path scan (`src/`, `examples/`, `benchmarks/`, `tests/`, `pyproject.toml`, `MANIFEST.in`) | Regex scan + YAML review | `0` secrets, `0` hardcoded personal paths (all YAML configs use relative paths) |

### CI Workflow Alignment Check (`.github/workflows/ci.yml` & `security.yml`)
- `ci.yml` matches local commands: `ruff check src tests examples/quickstart/sdk_demo.py`, `ruff format --check ...`, `mypy src/bitvigil`, `pytest -m "not perf"`, `pytest -m perf`, `bitvigil --version`, `bitvigil doctor`, `python examples/quickstart/sdk_demo.py`, `python -m build --outdir dist/`, plus `studio` `npm ci && npm run build`.
- `security.yml` runs `pip-audit` and `npm audit --omit=dev` (note: once pushed, `pip-audit` in CI will fail exit `1` until `pillow` ships a patched release for `CVE-2026-137940` or the workflow documents an explicit temporary ignore).

---

## 3. Unresolved Security Risks

1. **`pillow 13.0.0` — `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) [Open Upstream]:** No fixed version exists on PyPI (`LATEST: 13.0.0`). Affects `PIL.ImageMath` integer divide/modulo (`INT32_MIN / -1`, `% -1` → `SIGFPE` DoS on mode-`I` TIFFs). Verified `0` `ImageMath` references across `src/bitvigil/`, `tests/`, `torchvision/*.py`, and `reportlab/*.py`. Re-check once Pillow publishes a fix.
2. **Skipped local `+cpu` builds (`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`):** Not indexed by PyPI for `pip-audit`. Separate web review confirmed installed versions are already patched against `GHSA-v32g-mr63-3j83` (fixed `2.15.0`) and `CVE-2026-137507` (fixed `0.29.2`), but manual review does not guarantee exhaustive coverage of all possible unindexed advisories.
3. **In-process plugin trust boundary (documented):** Allow-listed third-party plugins run in-process with caller OS privileges. Auto-loading stays disabled by default.
4. **Localhost-only API:** No auth, TLS, or rate limiting; warns loudly on non-loopback `--host` binding.

---

## 4. Unresolved Technical & Documentation Risks

1. **Personal local paths inside `docs/implementation-plan.md` (included in sdist):** Lines 5, 12, 14, 39, and 47 mention `C:\newlocal disk d\bitvigil`, `C:\Users\user\.gitconfig`, and `C:\Users\user\agentic-awesome-skills` (and `docs/security-audit.md:66` uses example `C:\Users\user\...`). Scrub or redact these lines before publishing the sdist/public repo.
2. **Minor stale lines in `README.md`:**
   - Line 15 reads `"Planned scope:"` instead of `"Implemented scope:"`.
   - Line 71 reads `"Prefer safetensors or weights_only=True when model loading is added in Phase 2."` (already implemented).
   - Missing concise notice documenting open `pillow 13.0.0` `CVE-2026-137940`, PyTorch `+cpu` `pip-audit` limitation, `--redact-paths`, and API loopback-only scope.
3. **Minimum dependency floors (`pyproject.toml`):** Still declares `torch>=2.2,<3.0` and `torchvision>=0.17,<1.0`; consider raising floors to `torch>=2.15` / `torchvision>=0.29.2` once Python 3.11 CI wheels are confirmed.
4. **`mypy` `python_version = "3.12"`:** Required by `numpy 2.5+` PEP 695 stubs; Python 3.11 runtime compatibility depends on the CI matrix once pushed.
5. **Scientific scope disclosures (by design, never hidden):** Software-simulated faults only — **no physical hardware fault tolerance** and **no formal safety certification** (medical/aerospace/automotive/industrial). `ImageFolder` `dataset_sha256` uses streaming image-byte SHA-256 (differs from pre-Batch-A metadata hashes).
6. **Note on `task-1184` `Select-String`:** One directory path (`benchmarks\recipes`) threw a harmless directory-read warning inside PowerShell `Select-String`; YAML files inside were read directly and verified clean of local paths.

---

## 5. Legal & Governance Blockers (Human Action Required)

| File | Current Verified Placeholder | Required Owner Action |
| :--- | :--- | :--- |
| [LICENSE](../LICENSE) (line 190) | `Copyright [yyyy] [name of copyright owner]` | Replace with agreed year and legal copyright holder name |
| [CITATION.cff](../CITATION.cff) (lines 1, 8, 9) | `# Copyright attribution pending confirmation...`, `BitVigil Contributors (author list pending confirmation)`, stale Phase 1 abstract | Add confirmed author names, affiliations, repo URL, and updated abstract |
| [SECURITY.md](../SECURITY.md) (lines 4, 13) | `Phase 1 foundation`, no contact email or active advisory URL | Update supported-version text, add private security email, enable GitHub Private Vulnerability Reporting |
| [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md) (line 10) | `A dedicated private maintainer contact email will be added...` | Add real private enforcement email |

---

## 6. GitHub & CI Blockers (Human Action Required)

- Git `user.name` and `user.email` are unset locally and globally.
- Zero commits exist on `main`; all files are untracked.
- No remote repository (`git remote -v` empty) exists yet.
- `[project.urls]` in `pyproject.toml` is not set yet (pending real GitHub URL).
- `.github/workflows/ci.yml` and `.github/workflows/security.yml` have never executed on GitHub Actions (Linux + Windows + Python 3.11/3.12).
- GitHub security controls (branch protection, secret scanning, push protection, Dependabot alerts, Private Vulnerability Reporting) cannot be enabled until the repo exists.

---

## 7. Recommended Final Pre-Publish Sequence

1. Scrub local paths from `docs/implementation-plan.md` and fix the two stale lines + security/dependency note in `README.md`.
2. Supply confirmed owner details for `LICENSE`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and `[project.urls]`.
3. Configure Git `user.name` / `user.email`, create initial commit(s), create GitHub repository, push `main`.
4. Confirm `.github/workflows/ci.yml` passes on Linux & Windows (Python 3.11 + 3.12) and track `pillow` `CVE-2026-137940` in `.github/workflows/security.yml`.
5. Re-evaluate final verdict toward **`READY FOR PUBLIC RELEASE`**.
