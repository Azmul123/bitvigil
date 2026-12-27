# BitVigil — Pre-Release Audit Report

> **Audit Date:** 27 December 2026 | **Audited Version:** `bitvigil 0.1.0.dev0`
> **Rules Observed:** No product features implemented, no existing code modified, no commits/pushes/publishing performed, all checks executed fresh on the current workspace.

## Final Verdict: **`BLOCKED`**

BitVigil's core Python engine is technically sound for **local research and development**: `79/79` tests pass, `ruff check` / `ruff format` / `mypy` (`58` source files) pass cleanly, `9/9` saved `.bitvigil/` manifests (`68/68` files) verify OK, `0` critical security vulnerabilities or unsafe deserializers were found, and the built wheel runs offline SDK campaigns cleanly.

However, **public release is `BLOCKED`** due to:
1. Unresolved legal/governance placeholders (`LICENSE`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`).
2. Missing Git commits, Git identity, GitHub remote, and remote CI execution.
3. Two **High**-severity scientific comparison/consistency defects (`analysis/compare.py` ignoring `target_tensors` and opposite `accuracy_delta_abs` sign conventions between parameter and activation campaigns).
4. Missing `tests/`, `benchmarks/recipes/`, `examples/`, and `docs/` in the built sdist, plus several **Medium** reliability/provenance bugs documented below.

---

## 1. Fresh Execution Summary (27 December 2026)

| Check | Command / Target | Result |
| :--- | :--- | :--- |
| Lint | `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| Format | `ruff format --check src tests examples/quickstart/sdk_demo.py` | `81 files already formatted` (exit `0`) |
| Type check | `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Tests (all markers) | `pytest -m "unit or integration or scientific or perf"` | **`79 passed, 1 warning in 46.00s`** (exit `0`; `0` tests carry `@pytest.mark.perf`) |
| Frontend typecheck + build | `apps/studio`: `npm.cmd run typecheck` & `npm.cmd run build` | `dist/assets/index-ByKJyEzS.js` (`71.67 kB` gzip), built in `1.73s` (exit `0`) |
| Frontend prod audit | `apps/studio`: `npm.cmd audit --omit=dev` | `found 0 vulnerabilities` (exit `0`) |
| Artifact checksums | Re-hashed all `*manifest.sha256` under `.bitvigil/` | **`9` manifests, `68` files, `mismatches=0`** |
| Static security scan | Regex scan over `src/**/*.py` & `apps/studio/src/*` | `0` unsafe pickle/eval/exec/subprocess/XSS/secret hits (only `model.eval()`) |
| Wheel build | `setuptools.build_meta.build_wheel` | `bitvigil-0.1.0.dev0-py3-none-any.whl` (`110,993` B, `64` entries, `0` forbidden) |
| sdist build | `setuptools.build_meta.build_sdist` | `bitvigil-0.1.0.dev0.tar.gz` (`88,897` B, `92` entries, `0` forbidden; missing `tests/`, `benchmarks/recipes/`, `docs/`, `examples/`, `apps/studio/`) |
| Fresh venv (no deps) | `fresh_venv` (`pip install --no-deps`) | `import bitvigil` OK; `bitvigil --version` & `doctor` fail with `ModuleNotFoundError: torch` due to eager CLI imports |
| Built wheel SDK test | `fresh_venv` wheel (deps resolved via temp `.pth`) | `EXPORTS_OK: 9 []`; `WHEEL_SDK_CAMPAIGN: wheel-smoke completed 1 True`; CLI `--version`, `fault inspect-fp32`, `plugin list --json` exit `0` |
| API live audit | FastAPI `TestClient` against `.bitvigil/runs` | `/health` `200`, `/models` `200`, `/experiments` `200`, `404`/`400`/`422` error paths verified, CORS allow/block verified, `/passport` `200`; `PermissionError` on Windows temp DB cleanup |
| CLI smoke audit | `--version`, `model inspect`, `fault inspect-fp32`, `fault inspect-int8`, `campaign list/show/compare`, `benchmark list/validate-pair`, `plugin list --json` | All passed (exit `0`) after supplying `--raw-int` for `inspect-int8` |
| Python CVE scan | `pip-audit` / `safety` | **Not installed locally** in `.venv` (could not run offline CVE scan) |
| Git state | `git config --list --local`, `git remote -v` | No `user.name`/`user.email`, no commits, no remote |

---

## 2. Repository, Architecture, Packaging & Developer Experience Findings

### F-ARCH-01 — sdist omits tests, benchmark recipes, docs, examples, and Studio
- **Severity:** Medium
- **File/module affected:** `pyproject.toml` (`bitvigil-0.1.0.dev0.tar.gz`)
- **Evidence:** `SDIST_TOP_LEVEL: ['LICENSE', 'PKG-INFO', 'README.md', 'pyproject.toml', 'setup.cfg', 'src']`; `recipes=False docs=False studio=False tests=False`.
- **Why it matters:** Users/packagers downloading the PyPI sdist cannot run `pytest`, reproduce `benchmarks/recipes/`, or inspect documentation/examples.
- **Recommended correction:** Add `MANIFEST.in` (or setuptools sdist include configuration) including `tests/`, `benchmarks/`, `examples/`, `docs/`, and governance files while continuing to exclude `datasets/`, `.bitvigil/`, `node_modules/`, and `dist/`.
- **Blocks public release:** Yes (for clean PyPI source release).

### F-ARCH-02 — Eager heavy imports in `bitvigil.cli`
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/cli.py:13-30`
- **Evidence:** In `fresh_venv` (`--no-deps`), `import bitvigil` succeeded (`0.1.0.dev0`), whereas `bitvigil --version` and `bitvigil doctor` crashed immediately with `ModuleNotFoundError: No module named 'torch'`.
- **Why it matters:** Every trivial CLI call (`--version`, `doctor`, `plugin list`, `fault inspect-fp32`) pays full PyTorch/torchvision/SciPy startup overhead and prevents `bitvigil doctor` from diagnosing missing core dependencies.
- **Recommended correction:** Move heavy subcommand imports inside each `_handle_*` handler so `--version`, `doctor`, `plugin list`, and pure-Python `fault inspect-fp32` run instantaneously without importing PyTorch.
- **Blocks public release:** No (core deps install automatically via pip), recommended before `v0.1.0`.

### F-ARCH-03 — Missing `[project.urls]` and outdated `Development Status` / `mypy` target
- **Severity:** Low
- **File/module affected:** `pyproject.toml:1-32, 93-95`
- **Evidence:** No `[project.urls]` section (`Homepage`, `Repository`, `Issues`, `Changelog`). `classifiers` lists `Development Status :: 2 - Pre-Alpha`. `[tool.mypy] python_version = "3.12"` while `requires-python = ">=3.11,<3.14"`.
- **Why it matters:** Missing PyPI metadata links; mypy could miss Python 3.11 incompatibility if 3.12-only typing syntax is introduced.
- **Recommended correction:** Add `[project.urls]` once the GitHub URL exists, align `mypy` `python_version = "3.11"` (or run mypy on 3.11 in CI), and revisit classifier at `v0.1.0`.
- **Blocks public release:** No (except URLs before PyPI upload).

### F-ARCH-04 — `Experiment.export_passport()` omits `mitigation_results`
- **Severity:** Low
- **File/module affected:** `src/bitvigil/sdk.py:62-75`
- **Evidence:** `Experiment.build_passport()` accepts `mitigation_results`, `mission_profile`, and `gate_report`, whereas `Experiment.export_passport()` accepts only `mission_profile` and `gate_report`.
- **Why it matters:** SDK users cannot pass mitigation benchmark results directly into `export_passport()` without calling `build_passport()` + `export_passport()` manually.
- **Recommended correction:** Forward optional `mitigation_results: list[MitigationResult] | None = None` in `Experiment.export_passport()`.
- **Blocks public release:** No.

### F-ARCH-05 — Studio production build has no configurable API base URL and coerces `"NaN"`/`"Infinity"` to `null`
- **Severity:** Medium
- **File/module affected:** `apps/studio/src/api.ts:68-95`, `apps/studio/src/App.tsx:53`
- **Evidence:** All fetches use relative `/api/v1/...` (works only behind Vite dev proxy in `vite.config.ts`). `Number("NaN")` / `Number("Infinity")` serializes to `{"value": null}` in `JSON.stringify`, producing a `422` validation error instead of clear handling. Also note `plotly` is not installed/used in `apps/studio/package.json` (clean HTML tables only — no broken imports, just differing from early Phase 0 notes).
- **Why it matters:** Users serving `apps/studio/dist/` statically will hit 404s unless they configure a reverse proxy.
- **Recommended correction:** Support optional `VITE_API_BASE_URL`, document reverse-proxy requirement, and validate numeric input cleanly in the FP32 Bit Inspector form.
- **Blocks public release:** No (Studio is local dev preview).

### F-ARCH-06 — `ReportLab` PDF rendering lacks XML escaping and discloses only 1 of 2 truncations
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/reports/passport.py:411, 433-434, 459-461, 487, 586`
- **Evidence:** Values interpolated into `Paragraph(...)` (e.g., `experiment_id`, `license_notes`, `preprocessing`, `warnings`) are not escaped with `xml.sax.saxutils.escape`. `layer_vulnerability[:12]` truncates silently without a `"Top 12 Shown"` notice (unlike `per_trial_outcomes[:25]`, which is labeled).
- **Why it matters:** Strings containing `<`, `>`, or `&` can crash PDF generation with a ReportLab XML parser error; silent truncation risks omitting relevant vulnerable layers.
- **Recommended correction:** Escape all dynamic text passed to `Paragraph(...)` and explicitly disclose layer table truncation (`Up to 12 Shown; see passport.json for full list`).
- **Blocks public release:** No (fix strongly recommended before `v0.1.0`).

### F-ARCH-07 — `build_passport_from_run_dir()` stores CSV numbers as strings
- **Severity:** Low
- **File/module affected:** `src/bitvigil/reports/passport.py:228-229, 315`
- **Evidence:** `csv.DictReader` returns string dicts directly into `per_trial_outcomes`, whereas programmatic `build_passport()` writes typed floats/ints/bools/lists.
- **Why it matters:** Downstream consumers of `passport.json` see inconsistent JSON types depending on which builder produced it.
- **Recommended correction:** Parse CSV numeric/boolean/list columns into typed values before constructing `ReliabilityPassport`.
- **Blocks public release:** No.

### F-ARCH-08 — Zero tests marked `@pytest.mark.perf`, CI omits `sdk_demo.py` & wheel build
- **Severity:** Low
- **File/module affected:** `pyproject.toml:78`, `.github/workflows/ci.yml:47-63`
- **Evidence:** `pytest -m "unit or integration or scientific or perf"` collected the exact same `79` tests as `-m "not perf"`. CI runs `ruff check src tests` (skips `examples/quickstart/sdk_demo.py`), does not build wheel/sdist, and does not run `pip-audit`.
- **Why it matters:** Performance regressions and packaging breaks would not be caught automatically by CI.
- **Recommended correction:** Either add one lightweight `@pytest.mark.perf` regression test or mark the marker reserved; include `examples/quickstart/sdk_demo.py` and wheel build check in CI.
- **Blocks public release:** No.

---

## 3. Documentation & Governance Readiness Findings

### F-DOC-01 — `LICENSE` copyright placeholder unreplaced
- **Severity:** High
- **File/module affected:** `LICENSE:190`
- **Evidence:** `Copyright [yyyy] [name of copyright owner]`.
- **Why it matters:** Incomplete copyright notice in Apache-2.0 legal appendix.
- **Recommended correction:** Project owners must agree on year and legal copyright holder name and replace `[yyyy] [name of copyright owner]`.
- **Blocks public release:** **Yes.**

### F-DOC-02 — `CITATION.cff` has placeholder author and stale Phase 1 abstract
- **Severity:** Medium
- **File/module affected:** `CITATION.cff:3, 7-9`
- **Evidence:** `name: "BitVigil Contributors (author list pending confirmation)"` and `abstract: "... (Phase 1 foundation; fault simulation and reporting modules are planned)."`.
- **Why it matters:** GitHub's "Cite this repository" widget will display outdated, inaccurate metadata.
- **Recommended correction:** Confirm author list, affiliations, repository URL, and update abstract to match actual implemented capabilities.
- **Blocks public release:** **Yes.**

### F-DOC-03 — `SECURITY.md` & `CODE_OF_CONDUCT.md` missing contact emails & stale Phase 1 note
- **Severity:** High
- **File/module affected:** `SECURITY.md:4, 13`, `CODE_OF_CONDUCT.md:10`
- **Evidence:** `SECURITY.md` states `Phase 1 foundation` and has no private contact email or active advisory URL; `CODE_OF_CONDUCT.md` states enforcement email will be added before release.
- **Why it matters:** Researchers cannot privately report vulnerabilities or CoC incidents.
- **Recommended correction:** Add real maintainer contact address(es), update `SECURITY.md` supported version note, and enable GitHub Private Vulnerability Reporting.
- **Blocks public release:** **Yes.**

### F-DOC-04 — Stale `bitvigil doctor` scope note
- **Severity:** Low
- **File/module affected:** `src/bitvigil/provenance/environment.py:251-253`
- **Evidence:** `Scope note: Phase 11 release preparation complete locally. Long-term ecosystem items (Phase 12) remain planned roadmap objectives.`
- **Why it matters:** Contradicts `README.md`, `ROADMAP.md`, and `CHANGELOG.md` after Phase 12 `WP-12.1`–`WP-12.6`.
- **Recommended correction:** Update wording to reflect Phase 12 CPU-safe scope implemented locally and `WP-12.7` deferred.
- **Blocks public release:** No.

### F-DOC-05 — Missing Git identity, initial commits, remote repository, and live CI verification
- **Severity:** High
- **File/module affected:** Local `.git/` repository
- **Evidence:** `git config --list --local` and global `user.name`/`user.email` are unset; `git remote -v` is empty; all files are untracked.
- **Why it matters:** Cannot tag a release, run GitHub Actions CI, or publish a public repository until Git history and remote exist.
- **Recommended correction:** Owner confirms Git `user.name`/`user.email`, creates initial commit(s), pushes to GitHub, enables branch protection/secret scanning/Dependabot, and confirms CI passes on Linux + Windows.
- **Blocks public release:** **Yes.**

*(Detailed scientific and security findings are in [scientific-validation-audit.md](file:///C:/newlocal%20disk%20d/bitvigil/docs/scientific-validation-audit.md) and [security-audit.md](file:///C:/newlocal%20disk%20d/bitvigil/docs/security-audit.md); consolidated release gates are in [release-blockers.md](file:///C:/newlocal%20disk%20d/bitvigil/docs/release-blockers.md).)*
