# BitVigil — Unresolved Release Blockers

> **Updated:** 27 December 2026 | **Current Verdict:** **`BLOCKED`** (for public GitHub release)
>
> Only **genuinely unresolved blockers** are listed here. All resolved scientific (`F-SCI-01`–`10`), engineering (`F-ARCH-01`–`08`), security (`F-SEC-02`–`06`), `StarletteDeprecationWarning`, `setuptools` CVEs, and legal/contact metadata items (`LICENSE`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `pyproject.toml` authors/URLs) are preserved in their respective remediation reports:
> - [scientific-remediation-batch-a-report.md](scientific-remediation-batch-a-report.md)
> - [engineering-remediation-batch-b-report.md](engineering-remediation-batch-b-report.md)
> - [remediation-batch-c-report.md](remediation-batch-c-report.md)
> - [dependency-security-remediation-report.md](dependency-security-remediation-report.md)
> - [final-github-release-audit.md](final-github-release-audit.md)

---

## Active Unresolved Blockers

| ID | Severity | Owner | Area | Description & Action Required |
| :--- | :--- | :--- | :--- | :--- |
| **BLK-01** | High | Human | GitHub Repository | `https://github.com/Azmul123/bitvigil` returned HTTP `404`. Create the empty repository before pushing. |
| **BLK-02** | High | Human | Local Git & Remote | `user.name` / `user.email` unset, zero commits on `main`, and no `origin` remote configured (requires explicit owner approval). |
| **BLK-03** | High | Human | GitHub Actions CI | `.github/workflows/ci.yml` (Linux + Windows, Python 3.11/3.12, Studio) and `.github/workflows/security.yml` have never run on GitHub. |
| **BLK-04** | High | Human | GitHub Security Controls | Enable Private Vulnerability Reporting, branch protection on `main`, Dependabot alerts, secret scanning, and push protection once the repo exists. |
| **BLK-05** | Medium | Upstream (`pillow`) | Dependency Security (`CVE-2026-137940`) | `pip-audit --skip-editable` exits `1` on `pillow 13.0.0` (`LATEST: 13.0.0`, no upstream fix yet). Affects `PIL.ImageMath` (0 references in `src/bitvigil/`, `tests/`, `torchvision`, `reportlab`). Upgrade and re-audit once Pillow publishes a patched release. |

## Non-Blocking Audit Limitations (Tracked, Not Hidden)

- **`torch 2.16.0+cpu` / `torchvision 0.29.2+cpu`:** Skipped by `pip-audit` (local `+cpu` wheels not indexed on PyPI). Manual check confirmed patched against `GHSA-v32g-mr63-3j83` and `CVE-2026-137507`, though manual checks are not exhaustive.
- **Historical evidence strings:** `docs/final-release-readiness-review.md` quotes the pre-scrub local path string as historical audit evidence (not deleted).
- **Deferred Phase 12 scope:** `WP-12.7` (large LLMs, ONNX/TF adapters, GPU FI bridges, hosted portal).
