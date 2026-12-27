# BitVigil — Dependency Security Remediation Report

> **Date:** 27 December 2026 | **Version:** `bitvigil 0.1.0.dev0`
> **Summary Verdict:** **Zero vulnerabilities is NOT claimed.** `pip-audit --skip-editable` dropped from **6 advisories in 2 packages** to **1 unpatched upstream transitive advisory** (`pillow 13.0.0` — `CVE-2026-137940`), and `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, and editable `bitvigil` remain skipped by `pip-audit`'s PyPI lookup.

---

## 1. Per-Advisory Audit & Disposition

| Package & Original Version | Advisory ID (Aliases) | Fixed Version Available? | Version Selected | Compatibility Impact | Status / Remaining Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `setuptools 78.1.0` *(transitive via `torch`; build-system)* | `PYSEC-2025-49` (`CVE-2025-47273`, `GHSA-5rjg-fvgr-3xxf`) — `PackageIndex` path traversal | **Yes** (`78.1.1`) | **`84.2.1`** (`pyproject.toml`: `setuptools>=84.1.0`) | `Requires-Python: >=3.10` (compatible with BitVigil `>=3.11,<3.14`); `pip check` clean; wheel/sdist build OK | **Resolved** (verified absent in post-upgrade `pip-audit`) |
| `setuptools 78.1.0` | `PYSEC-2026-3447` (`CVE-2026-59890`, `GHSA-h35f-9h28-mq5c`) — `FileList` `MANIFEST.in` exclude/prune bypass during sdist build | **Yes** (`83.0.0`) | **`84.2.1`** | Directly protects BitVigil's `MANIFEST.in` pruning rules (`datasets/`, `.bitvigil/`, `node_modules/`) | **Resolved** (verified absent in post-upgrade `pip-audit`) |
| `setuptools 78.1.0` | `GHSA-xmj3-9gf7-h52w` — Windows legacy wheel `.dist-info/namespace_packages.txt` path escape | **Yes** (`84.1.0`) | **`84.2.1`** | Directly protects Windows environments | **Resolved** (verified absent in post-upgrade `pip-audit`) |
| `pillow 13.0.0` *(transitive via `torchvision`, `reportlab`)* | `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) — `PIL.ImageMath` `DIV_I`/`MOD_I` `INT32_MIN / -1` and `% -1` integer overflow (`CWE-190` → `SIGFPE` DoS on crafted mode-`I` TIFF) | **No** (`fix_versions: []`; PyPI `LATEST` is `13.0.0`) | Retained `13.0.0` *(do not downgrade to older versions with prior CVEs)* | None | **Open unpatched upstream advisory; exposure mitigated** — verified **0** hits for `ImageMath` in `src/bitvigil/`, `tests/`, `torchvision/*.py`, and `reportlab/*.py`. Only `tests/` imports `PIL.Image` directly (synthetic RGB test fixtures); `ImageFolder` loads RGB images. **Still monitor for patched Pillow release.** |

*(Note: `PYSEC-2025-49` and `PYSEC-2026-3447` each appeared twice in `pip-audit`'s table due to dual OSV/PyPI database records — totaling 5 `setuptools` rows + 1 `pillow` row = 6 reported advisories prior to remediation.)*

---

## 2. Separate Audit of Skipped Local `+cpu` Builds

`pip-audit` skips local-tag distributions not indexed on PyPI (`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, and editable `bitvigil`). Separate advisory review performed on 27 December 2026:

- **`torch 2.16.0+cpu`:** `GHSA-v32g-mr63-3j83` (arbitrary local text file read via `torch.load(..., weights_only=True)` affecting `2.14.0`–`2.14.1`) was **fixed in `2.15.0`**. Installed `2.16.0+cpu` is **patched** against this advisory. BitVigil also prefers zero-pickle `.safetensors` and enforces `weights_only=True` + file-size guards.
- **`torchvision 0.29.2+cpu`:** `CVE-2026-137507` (CVSS `7.1` High — tar extraction path traversal in `torchvision/datasets/utils.py:_extract_tar()` affecting `< 0.29.2`) was **fixed in `0.29.2`**. Installed `0.29.2+cpu` is **patched** against this advisory.
- **Remaining risk / recommendation:** Manual advisory search does not guarantee exhaustive coverage of all unindexed advisories in `+cpu` wheels. Monitor PyTorch/torchvision security releases on every minor upgrade. Optional future hardening (not silently applied here): consider raising minimum floors in `pyproject.toml` from `torch>=2.2` / `torchvision>=0.17` to `torch>=2.15` / `torchvision>=0.29.2` once Python 3.11 wheel compatibility is confirmed on CI.

---

## 3. Exact Changes Made

- **Upgraded in `.venv`:** `setuptools` `78.1.0` → **`84.2.1`** (`Requires-Python: >=3.10`). No other dependencies were blindly upgraded.
- **Modified [pyproject.toml](../pyproject.toml):** `[build-system] requires = ["setuptools>=84.1.0", "wheel"]`.

*(No changes to `LICENSE`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, Git identity, commits, or remote.)*

---

## 4. Verification Outputs (Executed 27 December 2026)

### Post-upgrade `pip-audit --skip-editable` (exit `1`)
```text
Found 1 known vulnerability in 1 package
Name   Version ID              Fix Versions
------ ------- --------------- ------------
pillow 13.0.0  CVE-2026-137940

Name        Skip Reason
----------- -------------------------------------------------------------------------------
bitvigil    distribution marked as editable
torch       Dependency not found on PyPI and could not be audited: torch (2.16.0+cpu)
torchvision Dependency not found on PyPI and could not be audited: torchvision (0.29.2+cpu)
```

### Full Regression & Build Suite
| Check | Actual Output |
| :--- | :--- |
| `pip check` | `No broken requirements found.` (exit `0`) |
| `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| `ruff format --check src tests examples/quickstart/sdk_demo.py` | `85 files already formatted` (exit `0`) |
| `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Complete `pytest` | **`98 passed in 36.85s`** (exit `0`, **0 warnings**) |
| `pytest -m perf` | **`3 passed, 95 deselected in 27.30s`** (exit `0`) |
| Studio `tsc --noEmit` & `vite build` | `dist/assets/index-BX8MqSOv.js` (`71.90 kB` gzip), `built in 4.00s` (exit `0`) |
| Wheel build (`setuptools 84.2.1`) | `bitvigil-0.1.0.dev0-py3-none-any.whl` (`115,854` B, `64` entries, `FORBIDDEN: []`) |
| sdist build (`setuptools 84.2.1`) | `bitvigil-0.1.0.dev0.tar.gz` (`195,000` B, `166` entries, `FORBIDDEN: []`, `SDIST_CONTENT_OK=True`) |
| Fresh isolated venv (`fresh_venv_depsec`) | Zero-deps `--version` exit `0`; with deps `doctor` `Status: OK`, `plugin list --json` `[]`, `fault inspect-fp32` OK, `FRESH_SDK_OK` (`completed True`); transient `build/` removed |

---

## 5. Remaining Open Items

1. **`pillow 13.0.0` (`CVE-2026-137940`):** Unpatched upstream (no fixed version on PyPI yet; unreachable in BitVigil's code paths). Re-run `pip-audit` via `.github/workflows/security.yml` once a fixed Pillow version ships.
2. **Skipped local `+cpu` builds:** `torch 2.16.0+cpu` and `torchvision 0.29.2+cpu` remain outside `pip-audit`'s PyPI index check.
3. **Human/governance/Git blockers (unchanged):** `LICENSE` copyright holder, `CITATION.cff` authors/URL, `SECURITY.md` / `CODE_OF_CONDUCT.md` contact emails, Git identity/commits/remote/CI, and `[project.urls]`.
