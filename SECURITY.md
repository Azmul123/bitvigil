# Security Policy

## Supported Versions

BitVigil is pre-1.0 (`0.1.0.dev0`, Phases 1–11 and CPU-safe Phase 12 `WP-12.1`–`WP-12.6` implemented locally). Only the latest release-candidate state on `main` is maintained.

## Key Security Controls

- **Safe model loading:** Prefers zero-pickle `.safetensors`; `.pt`/`.pth` strictly enforce `torch.load(..., map_location="cpu", weights_only=True)`, `dict[str, torch.Tensor]` validation, and configurable file-size limits (`2 GiB` default).
- **Safe config parsing & strict JSON:** YAML is parsed strictly via `yaml.safe_load` (`1 MiB` default cap); JSON uses `allow_nan=False` (RFC 8259 strict).
- **Manifest integrity verification:** Saved run loaders (`compare_campaign_runs`, `build_passport_from_run_dir`, and API detail/passport endpoints) verify `manifest.sha256` before trusting run artifacts.
- **Explicit opt-in plugins:** `PluginRegistry.discover_plugins()` reads `importlib.metadata` entry-point metadata only and never imports or executes plugin code. Allow-listed Python plugins execute in-process with the caller's OS privileges.
- **Localhost-only API default:** `bitvigil api serve` binds to `127.0.0.1` by default with zero auth/TLS/rate limiting and warns loudly when bound to a non-loopback address.
- **Path redaction:** `bitvigil report export --redact-paths` (and SDK `redact_paths=True`) strips local filesystem paths from exported Reliability Passports.
- **No default telemetry:** Local-first execution; no automatic network uploads of models, datasets, or results.

## Known Dependency Advisories & Audit Limitations

- **Open upstream advisory (`pillow 13.0.0`):** `pip-audit --skip-editable` reports **`CVE-2026-137940`** (`GHSA-rr9w-vmjp-9cg9`) affecting `PIL.ImageMath` integer divide/modulo (`INT32_MIN / -1`, `% -1` → `SIGFPE` DoS on crafted mode-`I` TIFFs). No patched version is available on PyPI yet (`LATEST: 13.0.0`). Empirical inspection found **zero** `ImageMath` references across `src/bitvigil/`, `tests/`, `torchvision/*.py`, and `reportlab/*.py`. Re-audit once Pillow publishes a fix.
- **Skipped local `+cpu` builds:** `pip-audit` skips `torch 2.16.0+cpu` and `torchvision 0.29.2+cpu` because local-tag wheels are not indexed on PyPI. Separate advisory checks confirmed installed versions are patched against `GHSA-v32g-mr63-3j83` (fixed in `2.15.0`) and `CVE-2026-137507` (fixed in `0.29.2`), but manual review is not exhaustive.
- **Zero vulnerabilities is not claimed.** Run `.github/workflows/security.yml` (`pip-audit` + `npm audit --omit=dev`) continuously once published.

## Reporting a Vulnerability

Do **not** open public issues for suspected security vulnerabilities.

- **Email:** [syedazmul786@gmail.com](mailto:syedazmul786@gmail.com)
- **GitHub Private Vulnerability Reporting:** https://github.com/Azmul123/bitvigil/security/advisories/new *(available once the GitHub repository is created and Private Vulnerability Reporting is enabled)*
