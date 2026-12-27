# BitVigil — Remediation Batch C Report (Final Security Hardening & Release Quality)

> **Date:** 27 December 2026 | **Version:** `bitvigil 0.1.0.dev0`
> **Scope:** `F-SEC-05`, `F-SEC-06`, `F-SEC-07`, `F-ARCH-03` through `F-ARCH-08`, `StarletteDeprecationWarning` (`httpx` → `httpx2`), and deterministic `@pytest.mark.perf` smoke tests. Legal ownership (`LICENSE`), author metadata (`CITATION.cff`), contact emails (`SECURITY.md`, `CODE_OF_CONDUCT.md`), Git identity/commits/remote, and `WP-12.7` were **not** modified. **Public release readiness is NOT claimed.**

---

## 1. Final Verification Summary (Executed 27 December 2026)

| Check | Command | Actual Result |
| :--- | :--- | :--- |
| Lint | `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| Format | `ruff format --check src tests examples/quickstart/sdk_demo.py` | `85 files already formatted` (exit `0`) |
| Type check | `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`, `python_version = "3.12"` — see `F-ARCH-03`) |
| Complete `pytest` (no exclusions) | `pytest` | **`98 passed in 43.39s`** (exit `0`, **0 warnings!**) |
| Perf tests separately | `pytest -m perf` | **`3 passed, 95 deselected in 39.13s`** (exit `0`) |
| Targeted re-check after Ruff/mypy fix | `pytest tests/integration/test_api.py tests/unit/test_remediation_batch_c.py tests/unit/test_io.py` | **`11 passed in 11.58s`** (exit `0`, **0 warnings**) |
| Dependency check | `python -m pip check` | `No broken requirements found.` (exit `0`) |
| Python CVE scan | `pip-audit --skip-editable` | **Executed live (exit `1`)** — **6 known advisories in 2 packages** (see `F-SEC-07` below) |
| Studio typecheck + build | `apps/studio`: `npm.cmd run typecheck` & `npm.cmd run build` | `dist/assets/index-BX8MqSOv.js` (`71.90 kB` gzip), `built in 1.76s` (exit `0`) |
| Studio prod npm audit | `apps/studio`: `npm.cmd audit --omit=dev` | `found 0 vulnerabilities` (exit `0`) |
| Wheel build | `setuptools.build_meta.build_wheel` | `bitvigil-0.1.0.dev0-py3-none-any.whl` (`115,863` B, `64` entries, `FORBIDDEN: []`, `Development Status :: 3 - Alpha`, `httpx2<3.0,>=2.0; extra == "dev"`) |
| sdist build | `setuptools.build_meta.build_sdist` | `bitvigil-0.1.0.dev0.tar.gz` (`191,383` B, `165` entries, `FORBIDDEN: []`, `SDIST_PERF=True`, `SDIST_RECIPES=True`) |
| Fresh venv smoke | `fresh_venv_c` | `--version` exit `0`, non-editable wheel import confirmed (`EXPORTS: 9`), `doctor` `Status: OK`; transient `build/` removed |

---

## 2. Changes by Finding

### `F-SEC-05` — File-size limits for YAML & model weight loading *(FIXED)*
- **Files:** `src/bitvigil/utils/io.py`, `src/bitvigil/models/loading.py`.
- **Changes:** Added `DEFAULT_MAX_YAML_BYTES = 1_048_576` (1 MiB) and `max_bytes` parameter to `load_yaml_safe()`. Added `DEFAULT_MAX_WEIGHTS_BYTES = 2 * 1024 * 1024 * 1024` (2 GiB) and `max_bytes` parameter to `safe_load_state_dict()`. Oversized files fail loudly before reading into memory.
- **Regression test:** `test_fsec05_yaml_and_weight_size_limits` (passed).

### `F-SEC-06` — Optional path redaction for Reliability Passports *(FIXED)*
- **Files:** `src/bitvigil/reports/passport.py`, `src/bitvigil/cli.py`, `src/bitvigil/sdk.py`.
- **Changes:** Added `redact_paths: bool = False` to `build_passport()`, `build_passport_from_run_dir()`, `Experiment.build_passport()`, and `Experiment.export_passport()`, plus `--redact-paths` CLI flag on `bitvigil report export`. Redacts `dataset_identity["source"]`, `environment["python_executable"]`, and `reproducibility_instructions` path reference to `<REDACTED_PATH>` without altering default workflows.
- **Regression test:** `test_fsec06_farch04_farch07_passport_redaction_mitigation_and_typed_csv` (passed).

### `F-SEC-07` — Reproducible `pip-audit` workflow & actual CVE scan *(EXECUTED — REAL ADVISORIES OPEN)*
- **File:** `.github/workflows/security.yml` (runs `pip-audit` and `npm audit --omit=dev` on push/PR/weekly cron/manual dispatch).
- **Local execution (`pip-audit --skip-editable`, exit `1`):**
  - `pillow 13.0.0`: `CVE-2026-137940` *(no fix version listed by OSV at scan time)*
  - `setuptools 78.1.0`: `PYSEC-2025-49` (fix `78.1.1`), `PYSEC-2026-3447` (fix `83.0.0`), `GHSA-xmj3-9gf7-h52w` (fix `84.1.0`) *(reported as 5 rows due to duplicate advisory mappings across databases)*
  - Skipped honestly: `bitvigil` (editable local install), `torch (2.16.0+cpu)` and `torchvision (0.29.2+cpu)` (CPU local-tag wheels not hosted on PyPI index; audit via PyTorch security advisories / release notes).
- **Status:** Workflow implemented; **6 real advisories remain open** in transitive/build dependencies (`pillow` and `setuptools`) and are **not** masked as zero vulnerabilities.

### `F-ARCH-03` — Metadata & mypy target review *(PARTIALLY FIXED; URLs intentionally deferred)*
- **File:** `pyproject.toml`.
- **Changes:** Updated classifier to `Development Status :: 3 - Alpha`. Tested setting `[tool.mypy] python_version = "3.11"` — confirmed failure on `.venv/Lib/site-packages/numpy/__init__.pyi:737` (`Type statement is only supported in Python 3.12 and greater [syntax]`), so restored `python_version = "3.12"` with explanatory comment. `[project.urls]` remains deferred until the real GitHub repository URL is created (no fake URL invented).

### `F-ARCH-04` — Forward `mitigation_results` in `Experiment.export_passport()` *(FIXED)*
- **File:** `src/bitvigil/sdk.py`.
- **Changes:** Added optional `mitigation_results` and `redact_paths` parameters to `Experiment.export_passport()`, forwarding both to `build_passport()`.
- **Regression test:** `test_fsec06_farch04_farch07_passport_redaction_mitigation_and_typed_csv` (passed).

### `F-ARCH-05` — Studio API base URL & `NaN`/`Infinity` validation *(FIXED)*
- **Files:** `apps/studio/src/api.ts`, `apps/studio/src/App.tsx`, `apps/studio/src/vite-env.d.ts`.
- **Changes:** Added optional `VITE_API_BASE_URL` (default `""` preserves Vite dev proxy). Added strict client-side validation rejecting empty, non-numeric, `NaN`, `Infinity`, and `-Infinity` strings in the FP32 Bit Inspector before calling `fetch()`, plus integer `[0, 31]` bit-index validation.
- **Verification:** `tsc --noEmit` & `vite build` passed (`71.90 kB` gzip).

### `F-ARCH-07` — Typed CSV parsing in `build_passport_from_run_dir()` *(FIXED)*
- **File:** `src/bitvigil/reports/passport.py`.
- **Changes:** Added `_parse_csv_trial_row()` converting CSV string columns into `int`, `float`, `bool`, `None`, `list[str]`, and `list[int]` matching `build_passport()`.
- **Regression test:** `test_fsec06_farch04_farch07_passport_redaction_mitigation_and_typed_csv` (passed).

### `F-ARCH-08` — CI SDK demo, wheel/sdist build, Ruff scope & `@pytest.mark.perf` tests *(FIXED)*
- **Files:** `.github/workflows/ci.yml`, `tests/perf/test_perf_smoke.py`.
- **Changes:** CI now lints/formats `examples/quickstart/sdk_demo.py`, runs `pytest -m perf`, executes `python examples/quickstart/sdk_demo.py`, and builds wheel + sdist via `python -m build --outdir dist/`. Added 3 deterministic, hardware-independent `@pytest.mark.perf` smoke tests (500 FP32 inspections, 10-file manifest verification, tiny `<10K`-param Transformer activation campaign memory cap).
- **Verification:** `pytest -m perf` → `3 passed, 95 deselected in 39.13s`.

### `StarletteDeprecationWarning` (`httpx` → `httpx2`) *(RESOLVED)*
- **Root cause:** `starlette 1.11.2` (`starlette/testclient.py:29-44`) imports `httpx2` first and emits `StarletteDeprecationWarning` when falling back to `httpx`.
- **Changes:** Installed `httpx2` (`2.18.2`) and replaced `httpx>=0.27,<1.0` with `httpx2>=2.0,<3.0` in `[project.optional-dependencies] dev` (`pyproject.toml`).
- **Verification:** `pip check` → `No broken requirements found.`; complete `pytest` → **`98 passed in 43.39s` with `0` warnings**.

---

## 3. Unresolved Issues (Release Readiness **Not** Claimed)

1. **Human / governance / Git blockers:** `F-DOC-01` (`LICENSE` copyright placeholder), `F-DOC-02` (`CITATION.cff` authors/URL/abstract), `F-DOC-03` / `F-SEC-01` (`SECURITY.md` / `CODE_OF_CONDUCT.md` contact emails), `F-DOC-05` (Git `user.name`/`user.email`, initial commits, GitHub remote, live CI verification), and `[project.urls]` in `pyproject.toml`.
2. **Open dependency advisories from live `pip-audit`:**
   - `setuptools 78.1.0` → upgrade environment/build-system to `>=84.1.0` to resolve `PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w`.
   - `pillow 13.0.0` → monitor `CVE-2026-137940` for upstream patched release (no fix version listed yet).
   - `torch 2.16.0+cpu` / `torchvision 0.29.2+cpu` → skipped by PyPI index lookup; review PyTorch advisories directly.
3. **Deferred Phase 12 scope:** `WP-12.7` (large LLMs, ONNX/TF adapters, GPU FI bridges, hosted benchmark portal).
4. **Known mypy constraint:** `[tool.mypy] python_version = "3.12"` required by `numpy 2.5+` stubs; Python 3.11 runtime compatibility is covered by CI matrix tests once pushed.
