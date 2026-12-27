# BitVigil — Final GitHub Release Audit

> **Audit Date:** 27 December 2026 | **Version:** `bitvigil 0.1.0.dev0`
> **Intended Repository:** `https://github.com/Azmul123/bitvigil`
> **Copyright Owner / Sole Author:** Syed Azmul Haque (`2026`)
> **Security & Code of Conduct Contact:** `syedazmul786@gmail.com`

## Executive Verdict: **`BLOCKED`**

BitVigil is **locally verified as a clean release candidate** (all legal metadata, author details, contact emails, project URLs, docs, tests, builds, manifests, and API/CLI/SDK smoke tests pass cleanly). However, **it is `BLOCKED` from being declared a live public GitHub release** strictly because:
1. `https://github.com/Azmul123/bitvigil` returned **HTTP `404`** (not created publicly yet).
2. Local Git has **no `user.name`/`user.email`, zero commits, and no `origin` remote** (intentionally left untouched pending your approval).
3. GitHub Actions CI (`ci.yml`) and Security (`security.yml`) have **never executed on GitHub**.
4. `pip-audit --skip-editable` exits **`1`** due to **1 unpatched upstream transitive advisory** (`pillow 13.0.0`, `CVE-2026-137940`, no fix version on PyPI yet) and skips local `+cpu` `torch`/`torchvision` builds. **This audit does NOT declare zero vulnerabilities.**

---

## 1. Every File Changed in This Final Release-Candidate Pass

| File | Change Summary |
| :--- | :--- |
| [LICENSE](../LICENSE) | Replaced only `[yyyy] [name of copyright owner]` → `Copyright 2026 Syed Azmul Haque` (complete 202-line Apache-2.0 text verified intact). |
| [CITATION.cff](../CITATION.cff) | Updated to valid CFF `1.2.0` with sole author `Syed Azmul Haque`, `date-released: 2026-12-27`, repo URL, `Apache-2.0`, and accurate abstract (zero placeholders). |
| [SECURITY.md](../SECURITY.md) | Updated supported version note, added `syedazmul786@gmail.com`, GitHub Private Vulnerability Reporting URL, security controls, and explicit `CVE-2026-137940` + PyTorch `+cpu` audit disclosures. |
| [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md) | Added private enforcement contact `syedazmul786@gmail.com`. |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Confirmed Apache-2.0 license (`Copyright 2026 Syed Azmul Haque`) and updated local check commands (`sdk_demo.py`, `pytest`, `pytest -m perf`). |
| [SUPPORT.md](../SUPPORT.md) | Removed stale Phase 1 wording; added GitHub Issues URL and security contact link. |
| [pyproject.toml](../pyproject.toml) | Added `authors = [{ name = "Syed Azmul Haque" }]` and `[project.urls]` (`Homepage`, `Repository`, `Issues`, `Changelog`, `Security`). |
| [README.md](../README.md) | Fixed stale `"Planned scope:"` and `"Phase 2"` lines; expanded Quick Commands; added explicit disclosures for `CVE-2026-137940`, PyTorch `+cpu` `pip-audit` skip, `--redact-paths`, loopback-only API default, and plugin trust boundary; updated license attribution. |
| [docs/implementation-plan.md](implementation-plan.md) | Marked as historical Phase 0 record and scrubbed literal local developer paths (`C:\newlocal disk d\bitvigil` → `<repo-root>`, `C:\Users\user\.gitconfig` → `~/.gitconfig`, `C:\Users\user\agentic-awesome-skills` → `~/agentic-awesome-skills`). |
| [docs/risk-register.md](risk-register.md) | Marked `R-12` (license copyright ownership) resolved. |
| [docs/release-blockers.md](release-blockers.md) | Updated to list **only** genuinely unresolved blockers (resolved history preserved in prior remediation reports). |
| [docs/final-github-release-audit.md](final-github-release-audit.md) | Created this report. |

*(No existing historical audit/remediation reports were deleted; no source code changes were required; no commits, pushes, publishes, or Git identity changes were performed.)*

---

## 2. Scientific & Security Claim Verification

Confirmed accurate across `README.md`, `SECURITY.md`, `CITATION.cff`, and implemented code:
- **Software-simulated vs. physical hardware faults:** Explicitly distinguished in code warnings, Passports, CLI, README, and CFF. Zero claims of physical hardware fault injection, medical/aerospace certification, or exhaustive reliability proof.
- **FP32 & INT8 fault-model limitations:** FP32 injects strictly into `torch.float32` parameters (preserving sNaN payloads, rejecting duplicate bit indices, verifying readback); INT8 requires explicit `dtype`, `scheme`, `scale`, `zero_point`, and `axis` and aligns scalar/tensor precision in FP32.
- **Deterministic replay, dataset hashing & reproducibility:** `FaultPlan` replay preserves `deterministic_bit_flip` / `additive_perturbation` mode and `targets`; `ImageFolderSynsetDatasetAdapter` hashes actual image bytes via streaming SHA-256; `CampaignConfig` enforces `seed >= 0`.
- **Comparability & statistical uncertainty:** `compare_campaign_runs()` enforces blocking `target_tensors` checks and emits Wilson CI overlap warnings; `0` observed failures never claim zero risk (upper Wilson bound always reported).
- **Protection overhead & limitations:** Held-out selective protection enforces `discovery_seed != heldout_seed`, measures exact backup bytes/latency overhead, and explicitly discloses unprotected tensors remain exposed.
- **Manifest integrity & safe model loading:** `verify_run_manifest()` validates `manifest.sha256` before reading saved runs; `.safetensors` preferred, `.pt`/`.pth` enforce `weights_only=True`, YAML (`1 MiB`) and weights (`2 GiB`) size caps enforced.
- **Plugin trust boundary:** Metadata-only discovery never imports/executes plugin code; explicitly allow-listed Python plugins execute in-process with caller OS privileges.

---

## 3. Commands Executed & Actual Results (27 December 2026)

| Check | Command | Actual Output / Status |
| :--- | :--- | :--- |
| Metadata validation | Python check (`CITATION.cff`, `LICENSE`, `pyproject.toml`) | `CITATION_CFF_OK: 1.2.0 0.1.0.dev0 2026-12-27`, `LICENSE_OK: lines=202, line190=Copyright 2026 Syed Azmul Haque`, `PYPROJECT_OK` (exit `0`) |
| Ruff lint | `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| Ruff format | `ruff format --check src tests examples/quickstart/sdk_demo.py` | `85 files already formatted` (exit `0`) |
| Type check | `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Dependency check | `python -m pip check` | `No broken requirements found.` (exit `0`) |
| Python CVE scan | `pip-audit --skip-editable` | **Exit `1`** — `pillow 13.0.0` `CVE-2026-137940` (`fix_versions: []`); skipped: `bitvigil` (editable), `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu` |
| Pillow upstream check | `pip index versions pillow` | `INSTALLED: 13.0.0`, `LATEST: 13.0.0` (no upstream patch yet) |
| Complete `pytest` | `pytest` | **`98 passed in 46.68s`** (exit `0`, **0 warnings**) |
| Performance tests | `pytest -m perf` | **`3 passed, 95 deselected in 19.34s`** (exit `0`) |
| Studio typecheck & build | `apps/studio`: `npm.cmd run typecheck && npm.cmd run build` | `dist/assets/index-BX8MqSOv.js` (`71.90 kB` gzip), `built in 2.64s` (exit `0`) |
| Studio npm audit | `apps/studio`: `npm.cmd audit --omit=dev` | `found 0 vulnerabilities` (exit `0`) |
| Wheel build | `setuptools.build_meta.build_wheel` | `bitvigil-0.1.0.dev0-py3-none-any.whl` (`117,051` B, `64` entries, `forbidden=[]`, `Author: Syed Azmul Haque`, all 5 `Project-URL`s present) |
| sdist build | `setuptools.build_meta.build_sdist` | `bitvigil-0.1.0.dev0.tar.gz` (`204,583` B, `168` entries, `forbidden=[]`, `SDIST_SECRET_HITS: []`) |
| Saved `.bitvigil/` integrity | Re-hash all `*manifest.sha256` | **`9` manifests, `68` files, `mismatches=0`** (excluded from package) |
| API smoke & DB cleanup | `TestClient` across all 8 endpoints + `store.close()` | All `8` routes returned `200`; `DB_CLEANUP_OK: True` |
| Fresh venv (`fresh_venv_rc`) | Zero-deps `--version`; with-deps `doctor`, `plugin list --json`, SDK offline campaign | `--version` exit `0`, `doctor` `Status: OK`, `plugin list --json` `[]`, `RC_FRESH_SDK` `completed True`; transient `build/` removed |
| GitHub existence check | `curl.exe -s -o NUL -w "%{http_code}" https://github.com/Azmul123/bitvigil` | `GITHUB_REPO_HTTP=404` |
| Git state check | `git branch --show-current`, `git remote -v`, `git log -n 1`, `git config --get user.*` | Branch `main`, zero commits, no remote, `user.name`/`user.email` unset |

---

## 4. Remaining Vulnerabilities, Limitations & Hygiene Notes

1. **`pillow 13.0.0` (`CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9`) — Open Unpatched Upstream:**
   - Latest PyPI version is `13.0.0` (`fix_versions: []`). Affects `PIL.ImageMath` integer divide/modulo (`INT32_MIN / -1`, `% -1` → `SIGFPE` DoS on mode-`I` TIFFs).
   - Verified `0` `ImageMath` references across `src/bitvigil/`, `tests/`, `torchvision/*.py`, and `reportlab/*.py`.
   - **CI impact:** `.github/workflows/security.yml` will exit `1` on `pip-audit` until Pillow ships a patch (do **not** hide/suppress it silently).
2. **`torch 2.16.0+cpu` & `torchvision 0.29.2+cpu` skipped by `pip-audit`:**
   - Not indexed on PyPI for automated scanning. Separately verified patched against `GHSA-v32g-mr63-3j83` (fixed `2.15.0`) and `CVE-2026-137507` (fixed `0.29.2`); manual checks are not exhaustive.
3. **Historical audit report text in sdist (`SDIST_PERSONAL_PATH_HITS`):**
   - Historical report `docs/final-release-readiness-review.md` quotes the pre-scrub local path string `newlocal disk d`, `agentic-awesome-skills`, and `.gitconfig` as audit evidence (preserved verbatim to respect the no-delete/no-rewrite rule for prior reports). `docs/implementation-plan.md` mentions generic `~/agentic-awesome-skills` and `~/.gitconfig`. Zero secrets, datasets, or `.bitvigil/` artifacts exist in either the wheel or sdist.
4. **Deferred scope (`WP-12.7`):** Large LLMs, ONNX/TF adapters, GPU FI bridges, and hosted benchmark portals remain unbuilt by design.
5. **Local-only API & in-process plugin model:** Documented clearly in `README.md` and `SECURITY.md`.
6. **Mypy target note:** `[tool.mypy] python_version = "3.12"` is required by `numpy 2.5+` PEP 695 stubs; Python 3.11 runtime compatibility will be verified by the GitHub Actions matrix once pushed.

---

## 5. GitHub Setup Steps Requiring Your Approval (Manual Next Actions in Priority Order)

1. **Create the GitHub repository:** Create `https://github.com/Azmul123/bitvigil` (empty — do not initialize with duplicate README/LICENSE).
2. **Approve/configure local Git identity** (never set automatically without permission):
   ```powershell
   git config --local user.name "Syed Azmul Haque"
   git config --local user.email "syedazmul786@gmail.com"
   ```
3. **Review staged file list, create the initial commit, and attach `origin`:**
   ```powershell
   git add .
   git status
   git commit -m "Initial release candidate: BitVigil 0.1.0.dev0"
   git remote add origin https://github.com/Azmul123/bitvigil.git
   git push -u origin main
   ```
4. **Verify GitHub Actions CI & Security workflows:** Confirm `.github/workflows/ci.yml` passes on Linux & Windows (Python 3.11 + 3.12) and Studio build passes. Review `.github/workflows/security.yml` (`pip-audit` will reflect the open `pillow 13.0.0` `CVE-2026-137940` until patched upstream).
5. **Enable GitHub security settings:** Branch protection on `main`, Private Vulnerability Reporting, Dependabot alerts, secret scanning, and push protection.
6. **Monitor Pillow upstream** for a patched release fixing `CVE-2026-137940`, then re-run `pip-audit` before tagging a stable `v0.1.0` release.
