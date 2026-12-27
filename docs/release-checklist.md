# BitVigil — Open-Source Release Preparation Checklist (Phase 11)

> **Status:** Release *preparation* complete locally. **No public repository, remote push, or release tag has been created.**

## Automated Local Checks Passed
- [x] `ruff check src tests examples/quickstart/sdk_demo.py` (`All checks passed!`)
- [x] `ruff format --check src tests examples/quickstart/sdk_demo.py` (`69 files already formatted`)
- [x] `mypy src/bitvigil` (`0 issues` across `50` source files)
- [x] `pytest -m "not perf"` (`67 passed`)
- [x] `apps/studio` TypeScript + Vite production build (`tsc --noEmit && vite build`)
- [x] Wheel build check verifies no weights, datasets, or `.bitvigil/` artifacts enter the distribution
- [x] Basic secret/token regex scan across tracked source, docs, and configs
- [x] GitHub workflows, PR template, issue templates, and Dependabot config added (`.github/`)

## Human Confirmations Required Before Public Release
1. **Copyright ownership (`LICENSE`):** Replace `[yyyy] [name of copyright owner]` in the Apache-2.0 `LICENSE` appendix once all contributors agree on ownership.
2. **Citation metadata (`CITATION.cff`):** Add confirmed author names, affiliations, and eventual Zenodo DOI / repository URL.
3. **Security & CoC contacts (`SECURITY.md`, `CODE_OF_CONDUCT.md`):** Add a real private maintainer contact email and enable GitHub Private Vulnerability Reporting, Dependabot alerts, secret scanning, and push protection.
4. **Git identity & remote:** Configure `git config user.name` / `user.email`, create the first commit(s), create the GitHub repository, push `main`, and verify `.github/workflows/ci.yml` passes on GitHub.
5. **Dataset/model notice:** Confirm `datasets/` and `.bitvigil/` remain excluded from Git (Imagenette2-320 photos are subject to ImageNet non-commercial research terms).
6. **Optional extras note:** Keep `pyproject.toml` clean for PyPI publishing (`passport`, `api`, `dev` extras).
