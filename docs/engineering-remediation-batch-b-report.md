# BitVigil — Engineering Remediation Batch B Report

> **Date:** 27 December 2026 | **Version:** `bitvigil 0.1.0.dev0`
> **Scope:** Strictly `F-ARCH-01`, `F-ARCH-02`, `F-ARCH-06`, `F-SEC-02`, `F-SEC-03`, `F-SEC-04`, and `F-DOC-04`. Legal ownership, author details, contact emails, Git setup, and `WP-12.7` were **not** modified. **Public release readiness is NOT claimed.**

---

## 1. Final Verification Summary (Executed 27 December 2026)

| Check | Command | Actual Output / Result |
| :--- | :--- | :--- |
| Lint | `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| Format | `ruff format --check src tests examples/quickstart/sdk_demo.py` | `83 files already formatted` (exit `0`) |
| Type check | `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Complete `pytest` (no exclusions) | `pytest` | **`93 passed, 1 warning in 63.13s`** (exit `0`; `StarletteDeprecationWarning` on `httpx`) |
| Perf tests separately | `pytest -m perf` | `93 deselected / 0 selected` (exit `5` — no tests carry `@pytest.mark.perf`) |
| Studio typecheck + build | `apps/studio`: `npm.cmd run typecheck` & `npm.cmd run build` | `dist/assets/index-ByKJyEzS.js` (`71.67 kB` gzip), `built in 3.17s` (exit `0`) |
| Wheel build | `setuptools.build_meta.build_wheel` | `bitvigil-0.1.0.dev0-py3-none-any.whl` (`114,848` B, `64` entries, `FORBIDDEN: []`) |
| sdist build | `setuptools.build_meta.build_sdist` | `bitvigil-0.1.0.dev0.tar.gz` (`184,157` B, `161` entries, `FORBIDDEN: []`, `tests=True examples=True docs=True recipes=True node_modules=False`) |
| Fresh venv (`--no-deps`) | `fresh_venv_b`: `bitvigil --version` & `import bitvigil` | `bitvigil 0.1.0.dev0` (`FRESH_VERSION_EXIT=0`, zero `torch` required) |
| Fresh venv (with deps via temp `.pth`) | `fresh_venv_b`: `doctor`, `plugin list --json`, SDK export check | `Status: OK`, `[opt]` extras shown, Phase 12 scope note shown, `[]`, `SDK_EXPORTS: 9 []`, loaded from `fresh_venv_b\Lib\site-packages\bitvigil\__init__.py` |
| Transient `build/` cleanup | Removed after wheel/sdist build | Confirmed removed |

---

## 2. Per-Finding Remediation Details

### `F-ARCH-01` — Source distribution inclusion rules *(VERIFIED FIXED)*
- **Root cause:** No `MANIFEST.in` existed, so `setuptools` omitted `tests/`, `benchmarks/recipes/`, `examples/`, and `docs/` from the sdist.
- **Changes:** Added [MANIFEST.in](../MANIFEST.in) including governance files, `pyproject.toml`, `.editorconfig`, `tests/*.py`, `benchmarks/*.{md,yaml,yml,json}`, `examples/*.{md,yaml,yml,json,py}`, and `docs/*.md`, while pruning `datasets`, `.bitvigil`, `apps/studio/node_modules`, `apps/studio/dist`, `build`, `dist`, and excluding bytecode/binaries/`.pth`/`.tgz`/`.db`/`.pdf`.
- **Verification:** `SDIST_ENTRIES: 161, FORBIDDEN: []`, `SDIST_INCLUDES: tests=True examples=True docs=True recipes=True node_modules=False`. `WHEEL_ENTRIES: 64, FORBIDDEN: []`.
- **Remaining limitation:** `apps/studio` source files are intentionally omitted from the Python sdist (distributed via the Git repository).

### `F-ARCH-02` — Lazy CLI imports & optional dependency reporting *(VERIFIED FIXED)*
- **Root cause:** `src/bitvigil/cli.py` eagerly imported `torch`, `torchvision`, `scipy`, `numpy`, and core subpackages at module import time.
- **Changes:** Moved heavy imports inside each `_handle_*` function in [cli.py](../src/bitvigil/cli.py) (`TYPE_CHECKING` used for type annotation only). Added friendly `ImportError` handling for optional extras `bitvigil[passport]` (`reportlab`) and `bitvigil[api]` (`uvicorn`, `fastapi`, `sqlalchemy`). Added `OPTIONAL_PACKAGES` display in `format_environment_report()` ([environment.py](../src/bitvigil/provenance/environment.py)).
- **Regression test:** `test_farch02_doctor_and_version_do_not_require_torch_import` (fresh subprocess asserts `'torch' not in sys.modules` before and after `plugin list --json`).
- **Verification:** Zero-dependency `fresh_venv_b` ran `bitvigil --version` with exit `0`. `bitvigil doctor` lists `[passport]` and `[api]` optional extra versions/install hints.
- **Remaining limitation:** `doctor` and `plugin list` still use `pydantic` (core lightweight dependency, no `torch`).

### `F-ARCH-06` — Passport PDF XML escaping & long layer identifiers *(VERIFIED FIXED)*
- **Root cause:** Dynamic strings were interpolated unescaped into ReportLab `Paragraph(...)`, and `layer_vulnerability[:12]` truncated silently.
- **Changes:** Escaped dynamic text passed to `Paragraph(...)` using `xml.sax.saxutils.escape`, wrapped long layer tensor identifiers inside `Paragraph` cells with `wordWrap="CJK"`, and labeled truncated layer tables (`Top 12 of N Shown`) in [passport.py](../src/bitvigil/reports/passport.py).
- **Regression test:** `test_farch06_passport_pdf_escapes_special_chars_and_long_layers` (special characters `<`, `>`, `&`, `"` and `15` long unbroken layer names).
- **Verification:** Valid `%PDF-` file generated with exit `0`.
- **Remaining limitation:** `per_trial_outcomes` remains capped at 25 rows (labeled in PDF heading); full rows always remain in `passport.json`.

### `F-SEC-02` — `manifest.sha256` integrity verification before reading runs *(VERIFIED FIXED)*
- **Root cause:** `compare_campaign_runs()`, `build_passport_from_run_dir()`, and API detail/passport endpoints loaded JSON/CSV directly without verifying `manifest.sha256`.
- **Changes:** Added `RunIntegrityError` and `verify_run_manifest()` in [export.py](../src/bitvigil/storage/export.py) (exported via `bitvigil.storage`), checking manifest presence, line format, SHA-256 hex format, unsafe/traversal filenames, symlink escape, file existence, SHA-256 digest match, and coverage of required files. Error messages cite relative artifact names only (never host paths). Integrated into [compare.py](../src/bitvigil/analysis/compare.py), [passport.py](../src/bitvigil/reports/passport.py), and [app.py](../src/bitvigil/api/app.py) (`409 Conflict` on integrity failure). Updated test helpers in `test_regression_compare.py` and `test_scientific_remediation_batch_a.py` to write valid `manifest.sha256`.
- **Regression test:** `test_fsec02_manifest_verification_valid_missing_tampered_and_traversal` and `test_fsec04_sqlite_close_duplicates_and_tampered_api_409`.
- **Verification:** Passed in full `pytest` (`93 passed`); verified error messages exclude `tmp_path`.
- **Remaining limitation:** Optional external JSON files (`--mission-profile`, `--mitigation-report`, `--gate-report`) supplied separately on the CLI are schema-validated via Pydantic rather than bound to the run's original `manifest.sha256`.

### `F-SEC-03` — Non-loopback API host warning *(VERIFIED FIXED)*
- **Root cause:** `bitvigil api serve --host 0.0.0.0` bound without warning despite having no auth or rate limiting.
- **Changes:** Kept safe default `--host 127.0.0.1`; added `is_loopback_host()` in [app.py](../src/bitvigil/api/app.py) and emitted a clear stderr `WARNING` in [cli.py](../src/bitvigil/cli.py) when binding outside `127.0.0.1`/`localhost`/`::1`, explaining zero auth, no rate limiting, and metadata/path exposure.
- **Regression test:** `test_fsec03_loopback_detection_and_non_loopback_warning`.
- **Verification:** Confirmed warning emitted on `--host 0.0.0.0` with `uvicorn.run` monkeypatched.
- **Remaining limitation:** API remains local-first without authentication/TLS; do not expose directly to untrusted networks.

### `F-SEC-04` — SQLite lifecycle, symlink containment, missing files & duplicate `campaign_id` *(VERIFIED FIXED)*
- **Root cause:** `MetadataStore` lacked `close()`/`dispose()` (causing Windows `WinError 32`), read `summary.json` before verifying symlink containment, silently overwrote duplicate `campaign_id`s, and API routes lacked `OSError`/`JSONDecodeError` handling.
- **Changes:** Added `close()` (`self.engine.dispose()`) and context manager support (`__enter__`/`__exit__`) to `MetadataStore` in [db.py](../src/bitvigil/api/db.py); called `app.state.store.close()` in `cli.py` `finally`. Added containment checks (`is_relative_to(resolved_root)`) **before** opening any file in `sync_from_runs_dir()`. Skipped duplicate `campaign_id` from distinct directories with a warning instead of overwriting. Added `409`/`404`/`422` handling in [app.py](../src/bitvigil/api/app.py).
- **Regression test:** `test_fsec04_sqlite_close_duplicates_and_tampered_api_409` (verifies Windows immediate file unlink after `with MetadataStore(...)`, duplicate skipping, tampered `409`, and post-index file removal).
- **Verification:** Passed in full `pytest` on Windows (`93 passed`).
- **Remaining limitation:** Duplicate `campaign_id` skipping keeps whichever directory sorts first lexicographically.

### `F-DOC-04` — Stale Phase 11 scope descriptions *(VERIFIED FIXED)*
- **Root cause:** `bitvigil doctor` still printed `"Phase 11 release preparation complete locally. Long-term ecosystem items (Phase 12) remain planned roadmap objectives."` and `cli.py` header/description still mentioned `"Phase 2"`.
- **Changes:** Updated scope line in [environment.py](../src/bitvigil/provenance/environment.py), cleaned `cli.py` docstring/description, and updated [test_cli.py](../tests/unit/test_cli.py) assertions.
- **Verification:** Confirmed updated output in `fresh_venv_b` `bitvigil doctor` and `test_cli.py`.

---

## 3. Still Open (Not in Batch B Scope)

- **Human/Governance blockers (unchanged):** `F-DOC-01` (`LICENSE` placeholder), `F-DOC-02` (`CITATION.cff`), `F-DOC-03` / `F-SEC-01` (`SECURITY.md` / `CODE_OF_CONDUCT.md` contact emails), `F-DOC-05` (Git identity, commits, remote, live GitHub CI).
- **Low/Deferred items:** `F-ARCH-03` (`[project.urls]`, `mypy` `python_version = "3.11"`, classifier), `F-ARCH-04` (`Experiment.export_passport` `mitigation_results`), `F-ARCH-05` (Studio `VITE_API_BASE_URL` & `NaN` input), `F-ARCH-07` (typed CSV parsing in hydrated Passport), `F-ARCH-08` (`@pytest.mark.perf` tests, CI `sdk_demo.py`/wheel check), `F-SEC-05..07` (file-size caps, `--redact-paths`, `pip-audit` CVE scan), and `StarletteDeprecationWarning` (`httpx` → `httpx2`).
- **Deferred Phase 12 scope:** `WP-12.7` (large LLMs, ONNX/TF adapters, GPU FI bridges, hosted benchmark portal).
