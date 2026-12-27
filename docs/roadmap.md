# BitVigil — MVP & Long-Term Roadmap

> **Honesty Rule:** Every item below is **planned**, not implemented. Move an item to "Implemented" only after tests pass, docs are updated, and the phase approval gate is signed off.

---

## Status Overview

- **Current state:** Phases 1–11 and all approved CPU-safe Phase 12 work packages (**Batch A**: `WP-12.1`, `WP-12.3`, `WP-12.4`; **Batch B**: `WP-12.2`; **Batch C**: `WP-12.5`, `WP-12.6`) are implemented and verified locally (`79` passing tests, `58` mypy-clean source files). Deferred scope (`WP-12.7`: large LLMs, ONNX/TF, GPU FI bridges, hosted benchmark portal) remains unbuilt by design.
- **Target first release (`v0.1.0` MVP):** Phases 1–4.
- **Post-MVP expansion:** Phases 5–12.

```mermaid
flowchart LR
    P0["P0: Discovery"] --> P1["P1: Foundation"]
    P1 --> P2["P2: Model/Data"]
    P2 --> P3["P3: FP32 Faults"]
    P3 --> P4["P4: Campaigns & MVP (v0.1)"]
    P4 --> P5["P5: INT8 & Adv Faults"]
    P5 --> P6["P6: Protection Lab"]
    P6 --> P7["P7: Mission Profiles & Gate"]
    P7 --> P8["P8: Reliability Passport"]
    P8 --> P9["P9: API & React Studio"]
    P9 --> P10["P10: SDK, CLI & Bench"]
    P10 --> P11["P11: Public Release"]
    P11 --> P12["P12: Ecosystem & Research"]
```

---

## Milestone 1: MVP (`v0.1.0` — CPU-Friendly Scientific Core)

| Phase | Goal | Key Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Discovery & Design | 6 planning docs in `docs/` | Approved scope, license decision, model/dataset choice |
| **Phase 1** | Repository & Core Foundation | `src/bitvigil/`, `pyproject.toml`, `.venv`, `bitvigil --version`, `bitvigil doctor`, CI (`pytest`/`ruff`/`mypy`), governance files | Clean editable install; CI green; honest README |
| **Phase 2** | Model & Dataset Onboarding | PyTorch FP32 CNN adapter, documented dataset adapter, tensor manifest, SHA-256 checksums, clean baseline evaluation | Reproducible baseline; original checksum unchanged |
| **Phase 3** | Deterministic FP32 Fault Engine | IEEE 754 binary32 bit-flip & basic perturbation models, `FaultPlan`/`FaultEvent`, isolated state cloning, replay | Toy-model tests exact; NaN/Inf handled; replay matches |
| **Phase 4** | Campaigns, Stats & Export | Repeated trials, stored seeds, random & layer-restricted campaigns, layer summaries, basic CIs (Wilson/bootstrap), JSON/CSV export, CLI, quickstart | Real CPU quickstart runs end-to-end; summaries match raw CSV; sampling labeled |

**Explicitly excluded from MVP:** React Studio, FastAPI/SQLite server, INT8/quantized faults, activation faults, LLMs/Transformers, real-time monitoring, hardware fault injection, full Protection Lab, PDF Passport, public leaderboard, cloud/auth/Kubernetes.

---

## Milestone 2: Reliability Engineering Workbench (Phases 5–8)

- **Phase 5 — INT8 & Advanced Fault Models:**
  - Explicit INT8 quantization adapter (symmetric/asymmetric, per-tensor/per-channel scale & zero point, signedness).
  - Multi-bit flips, burst/consecutive bit corruption, targeted bit-field sweeps (sign/exponent/fraction).
  - Optional activation-fault hooks (strictly separated from parameter faults).
  - *Gate:* Format-specific tests pass; unsupported quantization schemes fail loudly.
- **Phase 6 — Protection & Mitigation Lab:**
  - Finite/range checks, checksums/hashes, checkpoint & rollback, selective redundancy, selective higher precision (where supported).
  - Side-by-side clean vs. unprotected vs. protected metrics, latency/memory overhead, recovery fraction, explicit limitation disclosures.
  - *Gate:* At least one validated mitigation experiment with held-out verification and real overhead data.
- **Phase 7 — Mission-Aware Profiles & Release Gate:**
  - User-defined `MissionProfile` schemas (critical classes, degradation caps, latency/memory overhead budgets, minimum trials/coverage).
  - Deterministic `PASS` / `FAIL` / `INSUFFICIENT EVIDENCE` evaluation with criterion-level evidence links and non-certification warnings.
  - *Gate:* Unit tests cover all three outcomes and evidence-sufficiency edge cases.
- **Phase 8 — Reliability Passport:**
  - ReportLab PDF generator + machine-readable JSON + tabular CSV + SHA-256 manifest hashes.
  - Includes provenance, environment, tested & untested scope, limitations, statistical caveats, and reproducibility instructions.
  - *Gate:* Passport values strictly match raw stored experiment data; zero misleading badges.

---

## Milestone 3: Developer Platform & Public Release (Phases 9–11)

- **Phase 9 — BitVigil API & Studio:**
  - Versioned FastAPI service (`/api/v1/...`), SQLite + SQLAlchemy metadata DB, isolated subprocess campaign worker with cancel/timeout.
  - React + TypeScript + Vite + Plotly Studio: Overview, Models, Datasets, Experiment Wizard, Campaign Monitor, Vulnerability Map, Protection Lab, Mission Profiles, Reports, Settings.
  - Optional split into `packages/bitvigil-core`, `bitvigil-api`, `apps/studio` when justified.
  - *Gate:* End-to-end UI workflow matches Core/CLI outputs; accessibility and upload-security checks pass.
- **Phase 10 — Stable SDK, Full CLI & BitVigil Bench:**
  - Documented Python SDK, full CLI (`replay`, `benchmark list/run`, `report export`).
  - Versioned benchmark recipes with required provenance metadata and strict comparability rules.
  - *Gate:* Fresh-user quickstart and recipe replay succeed.
- **Phase 11 — Public Open-Source Release:**
  - Security & dependency review, license & asset audit, complete README with real executed demos/screenshots, SemVer tag, release workflow, Zenodo archival / `CITATION.cff`.
  - GitHub security hardening (Dependabot, secret scanning, push protection, branch protection).
  - Honest community outreach (zero fake stars, fake downloads, or misleading claims).

---

## Milestone 4: Advanced Research & Ecosystem (Phase 12 — Long-Term)

Retained from Blueprint §25:
- LLM & Transformer support (memory-aware, sharding/quantization-aware, attention/activation faults).
- Runtime computation faults & real-time fault monitoring (separate architecture from offline simulation).
- Automated recovery research (verified rollback/redundancy strategies).
- Embedded & Edge-AI constrained-device workflows.
- Domain research profiles: SpaceTech/radiation-inspired simulation, Healthcare AI research evaluation, Industrial monitoring research (never claiming clinical/aerospace/safety certification).
- CI/CD reliability regression checks (model v1 vs. v2 comparison).
- Cross-framework adapters (ONNX, TensorFlow).
- Hardware fault-injection bridges (e.g., NVBitFI on NVIDIA GPUs as a separate explicit integration).
- Third-party plugin ecosystem (with explicit API compatibility & opt-in execution).
- Community benchmark portal (governed to avoid incomparable leaderboards).

---

## Open-Source Growth Metrics (Aspirational, Not Guaranteed)
Track ethically once public: unique visitors, clones, stars/forks, release & package downloads, issues resolved, external PRs, contributors, verified reproducible benchmark submissions. Long-term ambition from blueprint: 10,000+ visitors/downloads over time — never pursued at the expense of scientific honesty.
