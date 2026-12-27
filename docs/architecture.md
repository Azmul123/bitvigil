# BitVigil — Proposed Technical Architecture

> **Status:** Proposed design (Phase 0). Nothing described here is implemented yet.

---

## 1. Architectural Principles

1. **Core engine as single source of truth:** All scientific logic, fault semantics, metrics, statistics, and validation live inside `bitvigil` (Python). CLI, API, SDK, and future React Studio are thin wrappers over Core contracts.
2. **Local-first & CPU-friendly:** Runs offline on an ordinary laptop (target baseline: 4-core CPU, 8 GB RAM, no GPU). No Kubernetes, Redis, Celery, or cloud dependency in MVP.
3. **Immutability & isolation:** Original model files and baseline in-memory state are never mutated. Fault injection always runs against a cloned `state_dict` / disposable model copy verified by SHA-256 checksums before and after campaigns.
4. **Explicit scientific semantics:** Software-simulated parameter faults are clearly distinguished from activation faults, runtime computation faults, and physical hardware faults.
5. **Safe by default:** Bounded trial budgets, strict Pydantic schema validation, safe YAML/JSON parsing, weight-only loading where possible, zero default telemetry, and no arbitrary code execution from configs or untrusted plugins.
6. **Incremental modularity:** Start with one `src/bitvigil/` Python package for Phases 1–8. Split into `packages/` + `apps/studio/` only in Phase 9 when API/Studio justify multi-package builds.

---

## 2. Layered System Architecture

```mermaid
flowchart TD
    subgraph Surfaces["User & Automation Surfaces"]
        CLI["BitVigil CLI (Phase 1+)"]
        SDK["Python SDK (Phase 10)"]
        API["FastAPI Service (Phase 9)"]
        UI["React + TS Studio (Phase 9)"]
    end

    subgraph Core["BitVigil Core Engine (src/bitvigil/)"]
        CFG["config/ — Pydantic Schemas & Validation"]
        PROV["provenance/ — Env Capture & Hashing"]
        ADP["adapters/ — ModelAdapter & DatasetAdapter"]
        MOD["models/ — Registry, Manifest & Checksums"]
        FLT["faults/ — FaultModels & IEEE 754 Bit Ops"]
        INJ["injection/ — Isolated Clone & Apply Engine"]
        CMP["campaigns/ — CampaignRunner, Seeds & Sampling"]
        MET["metrics/ — Classification & Fault-Impact Metrics"]
        STAT["statistics/ — Summaries, CIs & Warnings"]
        MIT["mitigation/ — Protection Lab (Phase 6)"]
        GATE["mission/ & gates/ — Release Gate (Phase 7)"]
        RPT["reports/ — Passport PDF/JSON/CSV (Phase 8+)"]
    end

    subgraph Storage["Local Persistence"]
        FS["Immutable Run Dirs (JSON/CSV/manifests)"]
        DB["SQLite Metadata DB (Phase 9)"]
        ART["External Model/Dataset Refs (No raw weights in DB)"]
    end

    CLI --> CFG
    SDK --> CFG
    UI --> API
    API --> CFG
    CFG --> CMP
    CMP --> ADP
    ADP --> MOD
    CMP --> FLT
    FLT --> INJ
    INJ --> MET
    MET --> STAT
    STAT --> MIT
    STAT --> GATE
    STAT --> RPT
    PROV --> FS
    CMP --> FS
    RPT --> FS
    API --> DB
    MOD --> ART
```

---

## 3. Component Responsibilities

| Module | Phase | Responsibility | Non-Responsibility |
| :--- | :--- | :--- | :--- |
| `config/` | 1 | Versioned Pydantic v2 schemas (`ExperimentConfig`, `FaultConfig`, `CampaignConfig`, etc.), strict unknown-field rejection, pre-run cross-field validation. | Running models or writing files. |
| `provenance/` | 1 | Capture OS, Python, PyTorch, NumPy, SciPy, CPU/RAM/GPU, deterministic flags, timestamps, and file SHA-256 digests. | Sending telemetry externally. |
| `models/` | 2 | Parameter manifest (tensor names, shapes, dtypes, byte sizes, element counts), model identity, checksum verification before/after runs. | Modifying original model files. |
| `adapters/` | 2 | Abstract `ModelAdapter` and `DatasetAdapter`; initial concrete implementations for PyTorch FP32 CNNs and documented classification datasets. | Fault selection or reporting. |
| `faults/` | 3 | IEEE 754 binary32 bit-field utilities (sign/exponent/fraction, subnormal/zero/`Inf`/`NaN` checks), deterministic/random fault models, `FaultPlan` generation. | Executing forward passes. |
| `injection/` | 3 | Deep-clone model state safely, apply `FaultPlan` in-place **only** on the disposable copy, emit `FaultEvent` records, support restoration/cleanup on exception. | Statistical aggregation. |
| `campaigns/` | 4 | Manage trial definitions, reproducible RNG seeding (Python, NumPy, PyTorch), uniform/stratified/layer-restricted sampling, cancellation, resource caps, paired evaluation loop. | Rendering charts or PDFs. |
| `metrics/` | 2 & 4 | Clean/faulted classification metrics (accuracy, top-k, per-class P/R/F1, confusion matrix), directional `D_abs`, `D_rel`, retention, non-finite prediction counts. | Inventing a universal reliability score. |
| `statistics/` | 4 | Per-campaign mean/median/SD/quantiles, Wilson CIs (binomial failure proportions), bootstrap CIs (where appropriate), zero-failure-in-N reporting, multiple-comparison caveats. | Claiming zero risk from finite trials. |
| `storage/` | 4 | Atomic writes to immutable per-experiment directories (`manifest.json`, `config.yaml`, `trials.csv`, `fault_events.csv`, `summary.json`). SQLite index added in Phase 9. | Embedding full model weights in DB/reports. |
| `mitigation/` | 6 | Pluggable `Mitigation` strategies (finite/range checks, checksums, rollback, selective redundancy), overhead measurement, explicit limitation metadata. | Claiming universal auto-repair. |
| `mission/` & `gates/` | 7 | User-defined `MissionProfile` thresholds and deterministic `PASS` / `FAIL` / `INSUFFICIENT EVIDENCE` evaluator with per-criterion evidence links. | Safety certification. |
| `reports/` | 4 (JSON/CSV), 8 (PDF) | Strict exporters (`allow_nan=False` for JSON with explicit non-finite tagging); ReportLab Reliability Passport PDF matching raw stored data. | Recomputing divergent metrics. |
| `plugins/` | 12 | Explicit opt-in registry with API-version checks and dependency declarations. | Auto-executing untrusted code. |

---

## 4. Core Internal Interfaces (Contracts)

Aligned with Blueprint §15.4:

- **`ModelAdapter`**: `load_model()`, `inspect_model()`, `clone_model()`, `get_parameter_manifest()`, `get_model_identity()`, `evaluate(inputs/loader)`, `restore_original_state()`.
- **`DatasetAdapter`**: `load_dataset()`, `validate_dataset()`, `get_dataset_identity()`, `get_preprocessing_manifest()`.
- **`FaultModel`**: `validate_config()`, `generate_fault_plan(manifest, rng)`, `apply_fault(state_copy, plan)`, `record_fault()`, `describe_fault()`.
- **`CampaignRunner`**: `prepare()`, `run_trial()`, `run_campaign()`, `cancel()`, `collect_results()`.
- **`Metric`**: `validate_inputs()`, `compute()`, `direction()` (`higher_is_better` / `lower_is_better`), `describe()`.
- **`Mitigation`**: `prepare()`, `apply_or_wrap()`, `evaluate_overhead()`, `describe_limitations()`.
- **`ReportExporter`**: `validate_record()`, `export_json()`, `export_csv()`, `export_pdf()`.

---

## 5. Data Model & Artifact Isolation

### 5.1 Logical Entities
`ModelRecord`, `DatasetRecord`, `Experiment`, `Trial`, `FaultEvent`, `AnalysisResult`, `MitigationResult`, `MissionProfile`, `Passport` (per Blueprint §16.1).

### 5.2 Immutable Run Directory Layout (MVP)
```text
.bitvigil/runs/<experiment_id>/
  config.json            # Validated, resolved experiment configuration
  environment.json       # OS, Python, PyTorch, NumPy, SciPy, hardware, seeds
  model_manifest.json    # Architecture, SHA-256, tensor shapes/dtypes (no weights)
  dataset_manifest.json  # Dataset id, split, preprocessing, sample count, digest
  baseline.json          # Clean metrics, latency, peak memory
  fault_events.csv       # Every injected fault coordinate, bit flip, before/after
  trials.csv             # One row per trial (seed, status, metrics, non-finite count)
  summary.json           # Aggregated stats, CIs, coverage labels, warnings
  manifest.sha256        # Integrity hashes of all run artifacts
```

- **No weight duplication on disk:** By default, faulted model weights are discarded after each trial; exact faulted states can be reconstructed by replaying `config.json` + `fault_events.csv` against the original checksum-verified model.
- **Exception safety:** Failed or cancelled runs write partial status (`status: "cancelled"` or `"failed"`) and never overwrite completed runs or the source model.

---

## 6. Execution & Security Boundaries

- **CPU-first execution:** Default worker runs in a single local process with bounded batch size and wall-clock/trial limits. In Phase 9 (Studio/API), campaigns move to an isolated subprocess worker (`multiprocessing` / subprocess with timeout and clean cancel signal) so crashes or OOM cannot take down FastAPI.
- **Model loading policy:**
  - Prefer `safetensors` or `torch.load(..., weights_only=True)` for user-supplied checkpoints.
  - Built-in pretrained CNN downloads come only from official `torchvision` registries with documented SHA-256 verification.
  - Reject arbitrary pickle files unless a future explicit opt-in flag + prominent security warning is added.
- **File & path hygiene:** Reject path traversal (`..`), enforce upload size limits in Phase 9, generate internal UUID filenames, and parse YAML exclusively with `yaml.safe_load`.
- **Privacy:** Local-first; zero network telemetry; reports never embed raw model weights or private dataset samples.

---

## 7. Future Evolution (Phase 9+)

- **API (`FastAPI` + `Uvicorn`):** Versioned routes under `/api/v1/...` (models, datasets, experiment validate/run/cancel/replay, results, passport, benchmarks) backed by SQLite via SQLAlchemy.
- **Studio (`React` + `TypeScript` + `Vite` + `Plotly`):** Thin client consuming OpenAPI schemas generated by FastAPI; no metric or fault math in TypeScript.
- **PostgreSQL & concurrent jobs:** Introduced only if multi-user/server deployment is actually required.
- **Hardware / external bridges:** Separate optional adapter packages (e.g., NVBitFI on Linux+NVIDIA) clearly separated from software parameter simulation.
