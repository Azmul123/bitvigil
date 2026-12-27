# BitVigil — Security Audit

> **Audit Date:** 27 December 2026 | **Audited Version:** `bitvigil 0.1.0.dev0`

## Verified Controls

- **Model deserialization (`src/bitvigil/models/loading.py`):** Prefers `.safetensors` (zero-pickle); `.pt`/`.pth` strictly enforce `torch.load(..., map_location="cpu", weights_only=True)` and verify `dict[str, torch.Tensor]`. Arbitrary extensions are rejected.
- **Config parsing & JSON serialization (`src/bitvigil/utils/io.py`):** Strictly `yaml.safe_load` (rejects non-dict roots) and `json.dumps(..., allow_nan=False)` (RFC 8259 strict).
- **Static pattern scan:** Zero hits for `pickle.`, `yaml.load(`, Python `eval(`, `exec(`, `subprocess`, `os.system`, `shell=True`, `weights_only=False`, `allow_nan=True`, `dangerouslySetInnerHTML`, `innerHTML`, `localStorage`, `TODO`/`FIXME`, or secret-key patterns across `src/**/*.py` and `apps/studio/src/*`.
- **Plugin boundary (`src/bitvigil/plugins/registry.py`):** `discover_plugins()` reads `importlib.metadata` metadata only without importing or executing plugin code; `load_allowed_plugins()` requires explicit allow-listing and validates `PluginManifest`, kind, major `api_version`, and required callable methods.
- **API CORS & validation (`src/bitvigil/api/app.py`):** Verified live via `TestClient`: allows `http://localhost:5173`, blocks `https://evil.example`, `allow_credentials=False`, `extra="forbid"` rejects unexpected JSON keys (`422`), traversal attempts `..%2Fsecret` (`404`) and `a%5Cb` (`400`) blocked, `_ensure_within_dir()` resolves paths before serving run files.
- **Frontend dependencies:** `npm.cmd audit --omit=dev` returned `found 0 vulnerabilities`.
- **Local-first privacy:** Zero default telemetry or external uploads anywhere in `src/bitvigil/`.

---

## Security Findings

### F-SEC-01 — `SECURITY.md` & `CODE_OF_CONDUCT.md` lack private contact channels
- **Severity:** High
- **File/module affected:** `SECURITY.md`, `CODE_OF_CONDUCT.md`
- **Evidence:** Both files state contact emails will be added before public release; GitHub Private Vulnerability Reporting is not active yet.
- **Why it matters:** External researchers have no confidential disclosure channel.
- **Recommended correction:** Add dedicated private contact email(s) and enable GitHub Private Vulnerability Reporting before publishing.
- **Blocks public release:** **Yes.**

### F-SEC-02 — Saved run directories are read without verifying `manifest.sha256`
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/analysis/compare.py:66-82`, `src/bitvigil/reports/passport.py:220-260`, `src/bitvigil/api/db.py:56-65`
- **Evidence:** All three loaders call `json.loads(...)` directly on `summary.json`, `config.json`, etc., without verifying digests against `manifest.sha256`.
- **Why it matters:** Tampered or corrupted run files on disk can produce fabricated regression verdicts, Reliability Passports, or API responses without warning.
- **Recommended correction:** Add a shared `verify_run_manifest(run_dir)` helper called by `compare_campaign_runs`, `build_passport_from_run_dir`, and API sync/detail routes (fail loudly or clearly flag unverified runs).
- **Blocks public release:** No (strongly recommended before `v0.1.0`).

### F-SEC-03 — No auth/rate-limit/loopback guard if `bitvigil api serve --host 0.0.0.0` is used
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/api/app.py`, `src/bitvigil/cli.py:649-656`
- **Evidence:** Default host is safe (`127.0.0.1`), and there is no authentication, request-body size limit, or rate limit. Passing `--host 0.0.0.0` exposes experiment manifests, absolute local paths, and passports on the LAN with zero auth or warning.
- **Why it matters:** Accidental non-loopback binding exposes local experiment metadata and enables unauthenticated CPU/IO load.
- **Recommended correction:** Emit a loud warning (or require `--allow-non-loopback`) when `--host` is not `127.0.0.1`/`localhost`/`::1`, and document localhost-only scope clearly.
- **Blocks public release:** No (default binds loopback only).

### F-SEC-04 — SQLite `MetadataStore` symlink-before-check, `campaign_id` collision, and missing `.dispose()`
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/api/db.py:42-89`, `src/bitvigil/api/app.py:157-179`
- **Evidence:**
  - `sync_from_runs_dir()` reads `rglob("summary.json")` and sibling JSONs before checking `_ensure_within_dir(run_dir, runs_dir)` (symlink inside `runs_dir` could index files outside `runs_dir`).
  - `experiment_id` is SQLite primary key, so two run directories sharing the same `campaign_id` silently overwrite one another.
  - No `close()`/`dispose()` method on `MetadataStore`; observed `PermissionError: [WinError 32]` on Windows during temporary DB cleanup.
  - `get_experiment_detail()` has no `try/except OSError/JSONDecodeError` if a file vanishes after indexing.
- **Why it matters:** Windows resource leak, potential symlink metadata read, and silent shadowing of experiments.
- **Recommended correction:** Verify `resolved_run_dir.relative_to(resolved_runs_dir)` before reading in `sync_from_runs_dir()`, add `close()` calling `self.engine.dispose()`, catch missing/corrupt files as `404`/`500` JSON errors, and reject/disambiguate duplicate `campaign_id`s.
- **Blocks public release:** No (fix recommended before `v0.1.0`).

### F-SEC-05 — No file-size cap on YAML configs or local weight files
- **Severity:** Low
- **File/module affected:** `src/bitvigil/utils/io.py:12-32`, `src/bitvigil/models/loading.py:67-105`
- **Evidence:** `read_text()` and `safetensors_load_file()` / `torch.load()` read files of arbitrary size into RAM with no size guard or YAML alias-expansion guard.
- **Why it matters:** Accidental or untrusted huge files could exhaust RAM on `8 GiB` laptops.
- **Recommended correction:** Add configurable soft size caps (e.g., `1 MiB` for YAML configs, warning threshold for weights exceeding available RAM).
- **Blocks public release:** No.

### F-SEC-06 — Local absolute filesystem paths persisted in manifests and Passports
- **Severity:** Low
- **File/module affected:** `src/bitvigil/adapters/datasets.py:261`, `src/bitvigil/reports/passport.py:334`, `src/bitvigil/provenance/environment.py:194`
- **Evidence:** `dataset_manifest.json` records `source=str(self.root)` and `environment.json` records `python_executable=sys.executable` (e.g., `C:\Users\user\...`).
- **Why it matters:** Sharing exported JSON/PDF Passports publicly can unintentionally reveal local usernames and directory layouts.
- **Recommended correction:** Add an optional `--redact-paths` flag on `report export` and note local-path inclusion in `docs/`.
- **Blocks public release:** No.

### F-SEC-07 — CSV formula injection risk & missing Python CVE audit tool (`pip-audit`)
- **Severity:** Low
- **File/module affected:** `src/bitvigil/storage/export.py:15-28`, `.venv` tooling
- **Evidence:** CSV fields starting with `=`, `+`, `-`, `@` are written verbatim without spreadsheet neutralization. `pip-audit` / `safety` are not installed locally, so automated Python dependency CVE scanning could not be executed in this offline audit.
- **Why it matters:** Opening untrusted campaign CSVs in Excel/Calc could trigger formula evaluation; unverified transitive CVEs in Python deps should be checked in CI.
- **Recommended correction:** Run `pip-audit` in CI (or before publishing) and optionally prefix dangerous leading characters on CSV export only when exporting user-supplied names (preserving numeric values like `-0.05`!).
- **Blocks public release:** No (run `pip-audit` before public tag).

### F-SEC-08 — In-process Python plugin trust boundary (documented)
- **Severity:** Low (accepted design risk)
- **File/module affected:** `src/bitvigil/plugins/registry.py`, `docs/plugins.md`
- **Evidence:** Allow-listed plugins run in-process with full caller OS privileges (standard Python entry-point model).
- **Why it matters:** Users who allow-list untrusted packages give those packages arbitrary code execution.
- **Recommended correction:** Already documented in `docs/plugins.md`; keep auto-loading strictly disabled.
- **Blocks public release:** No.
