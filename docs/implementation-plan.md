# BitVigil — Phase 0 Discovery & Implementation Plan *(Historical Planning Record)*

> **Historical Note:** This document preserves the original Phase 0 discovery plan (26 December 2026). For current implemented status, see [README.md](../README.md) and [ROADMAP.md](../ROADMAP.md).
>
> **Source of Truth:** `BITVIGIL MASTER PROJECT BLUEPRINT` (v1.0, prepared 26 December 2026), provided inline during project kickoff. Note: `BitVigil_Master_Project_Blueprint.txt` and the referenced presentation PPT are **not** currently present as files in `<repo-root>`.

---

## 1. Phase 0 Workspace & Environment Findings

### 1.1 Workspace & Git Status
- **Workspace path:** `<repo-root>` — **empty directory at Phase 0 kickoff** (no files, no code, no PPT, no blueprint file on disk).
- **Git repository:** Not initialized at Phase 0 kickoff (`.git` missing).
- **Git global identity:** Not configured (`~/.gitconfig` missing).
- **Git CLI:** `git` `2.56.0.windows.2` (MinGit on `PATH`); `PortableGit` `2.56.1.2` (`GNU bash 5.3.20`) installed at `%LOCALAPPDATA%\Programs\PortableGit`.
- **GitHub CLI (`gh`):** Not installed.

### 1.2 Hardware Profile (CPU-First Constraint)
- **OS:** Microsoft Windows 11 Pro (`10.0.26300`, 64-bit).
- **CPU:** 11th Gen Intel Core i5-1135G7 @ 2.40 GHz (4 cores / 8 logical processors).
- **RAM:** 7.67 GB total.
- **GPU:** Intel Iris Xe Graphics (integrated — **no NVIDIA CUDA GPU**).
- **Disk (`C:`):** 57.5 GB free / 174.11 GB used.

**Implication:** All MVP workloads **must** run cleanly on CPU with low memory footprint (~1–2 GB peak per campaign) and CPU-only PyTorch wheels. Large CNNs (e.g., ResNet-50 on full ImageNet), multi-GB LLMs, and GPU-only tools (NVBitFI/SASSIFI) cannot run locally on this machine.

### 1.3 Installed Toolchains & Packages
- **Python:** `3.12.10` (64-bit) with `pip 25.0.1`.
  - Pre-installed globally: `numpy 2.5.4`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pillow 13.0.0`, `opencv-python-headless 5.0.0.93`, `opencv-contrib-python-headless 5.0.0.93`, `packaging 26.3`, `fonttools 4.68.0`, `python-dateutil 4.0.0`, `tzdata 2026.6`, `qtfaststart 1.8`.
  - **Not yet installed:** `torch`, `torchvision`, `pydantic`, `pytest`, `ruff`, `mypy`, `fastapi`, `uvicorn`, `reportlab`, `safetensors`, `uv`, `poetry`, `conda`, `docker`.
- **Node.js:** `v24.20.0`, `npm 11.19.0`, `pnpm 12.14.0`. *(Note: PowerShell execution policy is `Undefined` -> defaults to `Restricted` on Windows PowerShell 5.1, so `.ps1` shims are blocked; use `.cmd` shims.)*
- **Note on Python isolation:** Global Python has `numpy 2.5.4`, which may lag or conflict with pinned PyTorch wheel constraints. Phase 1 **must** create a project-local `.venv`.

### 1.4 Installed Agent Plugins & Skills (Verified)
- **Superpowers** (`v7.0.2-agy.a9b6a98c`, 15 skills, enabled in Antigravity + copied to `~/.roo/skills`).
- **GSD Core** (`v1.25.0`, 73 skills, 14 hooks, `gsd` MCP server, configured with `GSD_BASH_PATH`).
- **CodeRabbit** (Antigravity plugin with 5 skills, authenticated as `Azmul123`, `region: us`; IDE extension `v0.28.1` in Antigravity IDE & VS Code).
- **Roo Code** (`v3.54.0` in Antigravity IDE & VS Code; 88 global skills pre-loaded in `~/.roo/skills`).
- **Agentic Awesome Skills** (`v23.4.0`, 3,867 skills cloned locally at `~/agentic-awesome-skills`, inactive by default to preserve context).

---

## 2. Blueprint Gaps, Contradictions & Observations

Reported separately per prompt instructions (without silently rewriting the vision):

1. **Missing files on disk:** Neither `BitVigil_Master_Project_Blueprint.txt` nor the presentation PPT exists inside `<repo-root>`. The inline blueprint text was used verbatim.
2. **Python version wording:** Blueprint §15.2 suggests Python 3.11 or a supported version; this PC has Python `3.12.10`. Targeting `requires-python = ">=3.11,<3.14"` satisfies both.
3. **Monorepo vs. MVP simplicity:** Blueprint §15.3 shows a 4-package monorepo (`bitvigil-core`, `bitvigil-cli`, `bitvigil-api`, `bitvigil-sdk`, `apps/studio`) but also warns: *"Do not create empty packages solely to make the repository look large."* Phase 1 should start as a single `src/bitvigil/` package (with CLI entry point) and split packages only in Phase 9 when API/Studio begin.
4. **Hardware ceiling:** 7.67 GB RAM and no CUDA GPU mean the MVP must default to a **small pretrained CNN** (e.g., `mobilenet_v3_small` or `resnet18`) on a **small, documented dataset subset** (e.g., CIFAR-10 test subset with explicit upsampling/normalization, or a license-verified small benchmark subset). Using CPU-only PyTorch wheels avoids ~2–3 GB of unnecessary CUDA binaries.
5. **Pretrained weight format security:** Blueprint §18.1 warns against unsafe pickle deserialization, while standard `torchvision` pretrained weights are pickle-backed `.pth` files. MVP policy: allow `torchvision` official registry weights (checksum-verified) and user-supplied `safetensors` / `weights_only=True` state dicts; reject arbitrary pickle loading unless explicitly gated and warned.
6. **FP32 non-finite serialization:** Exponent bit flips (bits 23–30) can produce `Inf`/`NaN`. Standard Python `json.dumps` emits non-standard `NaN`/`Infinity` tokens unless configured carefully; BitVigil schemas must represent non-finite values explicitly (e.g., tagged status + string marker or `null` with `non_finite_kind`) and count them in metrics.
7. **Presentation/brand scope:** Blueprint §21 mentions a logo, demo GIF, screenshots, and 10,000+ visitor/download ambition. None exist yet; no fabricated visuals or benchmark claims may be added before real runs complete.

---

## 3. Recommended MVP Project Structure (Phase 1–4)

Single installable Python package with clear module boundaries (evolvable to a workspace monorepo in Phase 9 without rewriting core logic):

```text
bitvigil/
  README.md
  LICENSE                  # TBD by team: Apache-2.0 (recommended) vs MIT
  CHANGELOG.md
  ROADMAP.md
  CONTRIBUTING.md
  CODE_OF_CONDUCT.md
  SECURITY.md
  CITATION.cff
  SUPPORT.md
  pyproject.toml
  .gitignore
  .editorconfig
  .github/
    workflows/ci.yml
  docs/
    implementation-plan.md
    architecture.md
    technical-decisions.md
    risk-register.md
    roadmap.md
    testing-strategy.md
  src/
    bitvigil/
      __init__.py
      cli.py               # Minimal CLI (version, doctor, validate, run, export)
      config/              # Pydantic experiment & fault config schemas
      models/              # Model identity, manifest, checksums, cloning
      adapters/            # ModelAdapter & DatasetAdapter (PyTorch CNN first)
      faults/              # FP32 IEEE 754 bit-flip & fault-plan models
      injection/           # Isolated state-dict / parameter injection engine
      campaigns/           # Campaign runner, seeds, sampling policies
      metrics/             # Classification & fault-impact metrics
      statistics/          # Trial summaries, Wilson/bootstrap CIs, warnings
      provenance/          # Environment capture & artifact hashing
      storage/             # Immutable run directories, JSON/CSV writers
      utils/               # Safe YAML/JSON I/O, validation helpers
  examples/
    quickstart/            # Runnable MVP config & short guide
  tests/
    unit/
    integration/
    scientific/            # Deterministic toy-model bit-flip validations
```

---

## 4. Dependency Plan & License Compatibility

All core dependencies use permissive licenses compatible with both **Apache-2.0** and **MIT**:

| Phase | Package | Purpose | License |
| :--- | :--- | :--- | :--- |
| MVP (Core) | `torch` (CPU wheel) | Model loading, tensor ops, inference | BSD-3-Clause |
| MVP (Core) | `torchvision` (CPU wheel) | Pretrained CNN + dataset transforms | BSD-3-Clause |
| MVP (Core) | `numpy` | IEEE 754 bit-level views (`float32`/`uint32`), math | BSD-3-Clause |
| MVP (Core) | `scipy` | Statistical intervals & checks | BSD-3-Clause |
| MVP (Core) | `pydantic` (`>=2`) | Strict config & result validation | MIT |
| MVP (Core) | `PyYAML` | Safe YAML parsing (`yaml.safe_load`) | MIT |
| MVP (Core) | `safetensors` | Safe weight-only loading/saving (preferred format) | Apache-2.0 |
| MVP (Dev) | `pytest`, `ruff`, `mypy` | Testing, linting/formatting, static types | MIT / Apache-2.0 / MIT |
| Phase 8 | `reportlab` | PDF Reliability Passport export | BSD (modified) |
| Phase 9 | `fastapi`, `uvicorn`, `sqlalchemy` | API server + SQLite persistence | MIT / BSD-3-Clause / MIT |
| Phase 9 | `react`, `typescript`, `vite`, `plotly` | BitVigil Studio frontend | MIT / Apache-2.0 / MIT / MIT |

*(Exact versions will be verified and constrained inside `pyproject.toml` during Phase 1 against Python 3.12 CPU wheels on Windows.)*

---

## 5. Phased Implementation Plan

Every phase enforces the development loop: inspect -> plan -> implement minimal scope -> run tests/lint/types -> review diff -> update docs -> **human approval gate**.

### Phase 0 — Technical Discovery & Design *(Complete — Approved)*
- **Deliverables:** 6 docs in `docs/` (`implementation-plan.md`, `architecture.md`, `technical-decisions.md`, `risk-register.md`, `roadmap.md`, `testing-strategy.md`).
- **Exit criteria:** User approves architecture, license candidate, initial model/dataset choice, and Phase 1 scope.

### Phase 1 — Repository & Core Foundation *(Implemented — Awaiting Review)*
- **Scope:**
  - Initialize `git` repo (after user confirms identity/remote preference), `.gitignore`, `.editorconfig`, `pyproject.toml` (`src/bitvigil/`), `.venv` instructions, and community/governance files (`README.md`, `LICENSE` after choice, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, `SUPPORT.md`, `CHANGELOG.md`, `ROADMAP.md`).
  - Minimal CLI: `bitvigil --version` and `bitvigil doctor` (reports Python, OS, CPU/RAM, installed optional backends, warns on missing/incompatible deps).
  - Tooling: `pytest`, `ruff`, `mypy`, GitHub Actions `ci.yml`.
- **Complexity:** Low (small, clean scaffold).
- **Acceptance criteria:**
  1. Clean editable install (`pip install -e .[dev]`) in a fresh `.venv` succeeds on Python 3.12.
  2. `bitvigil --version` and `bitvigil doctor` run cleanly and output accurate local environment facts.
  3. `pytest`, `ruff check`, `ruff format --check`, and `mypy` pass with 0 errors.
  4. CI workflow YAML is valid and mirrors local checks.
  5. No placeholder features falsely advertised as implemented; `README.md` states exact current status.

### Phase 2 — Model & Dataset Onboarding
- **Scope:** `ModelAdapter` and `DatasetAdapter` for **one** documented pretrained PyTorch CNN (recommended: `resnet18` or `mobilenet_v3_small` — FP32) and **one** documented dataset workflow with preprocessing manifest. Parameter manifest extraction, SHA-256 checksum verification, baseline evaluation (accuracy, top-k, per-class metrics, confusion matrix, latency, peak RAM), and original-state immutability invariant.
- **Complexity:** Low–Medium.
- **Acceptance criteria:** Clean baseline reproduces within declared tolerance; original model checksum is identical before and after evaluation; missing/invalid datasets fail cleanly before execution.

### Phase 3 — Deterministic FP32 Fault-Injection Engine
- **Scope:** IEEE 754 binary32 bit-inspection utilities (sign bit 31, exponent bits 30–23, fraction bits 22–0; explicit finite/subnormal/zero/`Inf`/`NaN` classification), deterministic parameter bit-flip and basic perturbation fault models, `FaultPlan` + `FaultEvent` schemas, isolated cloned-state injection, and exact fault-plan replay.
- **Complexity:** Medium (highest scientific-correctness care).
- **Acceptance criteria:** Hand-calculated toy-model tests confirm exact IEEE 754 bit flips (sign, exponent, fraction, NaN/Inf, subnormal); original model checksum unchanged; no-fault plan reproduces baseline; fault plan replays identically.

### Phase 4 — Campaigns, Analysis & MVP Release (`v0.1.0`)
- **Scope:** `CampaignRunner` with bounded trial budgets, repeated trials with stored seeds (Python/NumPy/PyTorch), uniform random and layer-restricted campaigns (plus stratified sampling), paired baseline comparison, layer-level degradation & vulnerability summaries, basic statistical summaries (mean/median/SD/quantiles, Wilson interval for failure rates, explicit zero-failure-in-N wording, multiple-comparison warning), JSON/CSV export (strictly handling non-finite values), CLI (`experiment validate/run/list/show`), and quickstart example.
- **Complexity:** Medium.
- **Acceptance criteria:** End-to-end MVP quickstart runs on CPU within documented time/RAM; summaries match raw trial rows in automated tests; sampled vs. exhaustive scope is explicitly labeled; `README.md` documents verified commands and real output only.

### Phases 5–12 (Post-MVP — Detailed in `docs/roadmap.md`)
- **Phase 5:** INT8 (explicit scale/zero-point/signedness/scheme metadata), multi-bit/burst faults, optional activation hooks.
- **Phase 6:** Protection Lab (finite/range checks, checksums, checkpoint/rollback, selective redundancy, overhead measurement, honest limitations).
- **Phase 7:** Mission-Aware Profiles & Release Gate (`PASS` / `FAIL` / `INSUFFICIENT EVIDENCE` — never safety certification).
- **Phase 8:** Reliability Passport (ReportLab PDF + JSON + CSV + manifest hashes).
- **Phase 9:** FastAPI backend + SQLite persistence + React/TypeScript/Vite BitVigil Studio (split monorepo packages when justified).
- **Phase 10:** Stable Python SDK, full CLI (`replay`, `benchmark`), versioned BitVigil Bench recipes.
- **Phase 11:** Public Open-Source Release (`v0.x`/`v1.0` readiness: security audit, license review, release automation, Zenodo citation).
- **Phase 12:** Long-term ecosystem (Transformers/LLMs, ONNX/TF adapters, runtime monitoring, recovery research, edge/embedded, hardware-FI bridges such as NVBitFI, plugins, community benchmark portal).

---

## 6. Research & Competitive Positioning Summary

Verified from repository/PyPI metadata (distinct from BitVigil proposals):

| Project | Verified Scope | Verified License | Key Distinction vs. BitVigil |
| :--- | :--- | :--- | :--- |
| **PyTorchFI** (`pytorchfi/pytorchfi`) | Runtime weight/neuron perturbation for PyTorch (UIUC RSim + NVIDIA, ~133 stars) | NCSA | Low-level perturbation library; BitVigil adds campaigns, provenance, stats, gates, Passport |
| **TensorFI** (`DependableSystemsLab/TensorFI`) | Operator-level TensorFlow fault injection (TensorFI 2 also MIT) | MIT | TensorFlow-only; lower workflow/reporting integration |
| **MRFI** (`fffasttime/MRFI`, arXiv:2306.11758) | Configurable multi-resolution PyTorch fault injection | MIT | Strong academic FI core; BitVigil targets full lifecycle, mission profiles, mitigation overhead, Passport |
| **GoldenEye** (`ma3mool/goldeneye`) | Functional simulator for traditional & emerging numerical formats in PyTorch | MIT | Deep numeric-format research; BitVigil focuses on accessible engineering workflow & release evidence |
| **NVBitFI** (`NVlabs/nvbitfi`) | GPU SASS register-level dynamic binary instrumentation | Apache-2.0 | Hardware/GPU-architecture level (requires NVIDIA GPU); future bridge target, out of MVP scope |
| **SASSIFI** (`NVlabs/sassifi`) | Older GPU instruction-level FI (deprecated in favor of NVBitFI) | BSD-3-Clause | Legacy CUDA reference only |
| **TorchFI** (`bfgoldstein/torchfi`) | PyTorch fault-injection research framework | Apache-2.0 | Research library without full campaign/Passport workflow |
| **IBM ART** (`Trusted-AI/adversarial-robustness-toolbox`) | Adversarial ML security (evasion, poisoning, etc.) | MIT | Different threat model (adversarial inputs vs. memory/parameter faults), useful plugin/architecture reference |

**Verified research gaps / BitVigil value proposition (proposal, not claimed invention):**
BitVigil does **not** claim to have invented neural-network fault injection, bit flips, or vulnerability analysis. Its value lies in integrating model onboarding, isolated reproducible campaigns, explicit statistical uncertainty, mission-aware acceptance gates, mitigation cost-benefit benchmarking, experiment replay, developer tooling (CLI/SDK/Studio), and a traceable Reliability Passport into one local-first, honest, open-source workbench.
