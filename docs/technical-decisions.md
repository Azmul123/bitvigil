# BitVigil — Technical Decisions & ADRs (Phase 0)

> **Status:** Approved Architecture Decision Records (`ADR-001`–`ADR-012` approved at Phase 0 gate, 26 December 2026). `ADR-011` copyright ownership attribution remains pending contributor confirmation. `ADR-013` deferred to Phase 9.

---

## ADR-001: Repository Layout — Single Package for MVP, Monorepo Later
- **Status:** Accepted (Phase 0 gate).
- **Context:** Blueprint §15.3 illustrates a 4-package monorepo (`bitvigil-core`, `bitvigil-cli`, `bitvigil-api`, `bitvigil-sdk`, `apps/studio`) but cautions against creating empty packages.
- **Decision:** Start Phases 1–8 with a single `src/bitvigil/` package managed by one `pyproject.toml` (including the CLI entry point). Keep module boundaries strictly decoupled so extracting `bitvigil-api` / `apps/studio` in Phase 9 is mechanical.
- **Alternatives rejected:**
  - *Full empty monorepo on Day 1:* Adds build/CI/tooling overhead with zero functional value for MVP.
  - *Flat scripts folder:* Hard to install, test, version, and extend cleanly.

## ADR-002: Python Version & Environment Isolation
- **Status:** Accepted (Phase 0 gate).
- **Context:** Blueprint §15.2 suggests Python 3.11+ pending compatibility checks. This machine runs **Python 3.12.10** with global `numpy 2.5.4`.
- **Decision:** Declare `requires-python = ">=3.11,<3.14"` and develop inside a dedicated `.venv` using **CPU-only PyTorch wheels** (`https://download.pytorch.org/whl/cpu`).
- **Rationale:** Matches host Python, avoids global package conflicts (`numpy 2.5.4`), saves multiple GB of CUDA binaries on an Intel-only laptop (57.5 GB free disk).
- **Alternatives rejected:** Using global site-packages (risks dependency breakage); installing CUDA wheels (wasted disk/RAM on Iris Xe).

## ADR-003: Initial Model & Dataset Scope (CPU-Friendly MVP)
- **Status:** Accepted (Phase 0 gate — **MobileNetV3-Small** selected).
- **Context:** Machine has 4-core i5-1135G7, 7.67 GB RAM, no CUDA GPU. Repeated fault-injection trials evaluate the validation subset once per trial.
- **Decision:**
  - Primary pretrained CNN: **`mobilenet_v3_small`** (FP32, ~2.5M params, ~10 MB weights) — selected for fast CPU-only execution and low RAM use.
  - Keep `ModelAdapter` modular so **`resnet18`** (~11.7M params) and other architectures can be added cleanly later.
  - Pair with a small, fixed, documented image-classification subset for CPU campaigns (Phase 2), plus a deterministic synthetic tiny CNN for fast unit/scientific tests (<1 s).
- **Alternatives rejected:** ResNet-50 / ViT on full ImageNet (infeasible on 8 GB CPU laptop for repeated campaigns).

## ADR-004: Fault Simulation Semantics — FP32 IEEE 754 Bit Flips First
- **Status:** Accepted (aligned with Blueprint §8).
- **Context:** Bit flips in floating-point weights have highly non-uniform effects across sign (bit 31), exponent (bits 30–23), and fraction (bits 22–0). INT8 depends on quantization scheme, scale, zero point, and signedness.
- **Decision:**
  - MVP supports **software-simulated FP32 parameter bit flips** (explicitly documented as *not* physical hardware faults and *not* activation/register faults).
  - Use NumPy `view(np.uint32)` / explicit little-endian bitmask XOR (`^ (1 << bit_index)`) with documented bit-indexing convention (LSB = 0, MSB sign bit = 31).
  - Classify before/after values into: `normal`, `subnormal`, `zero`, `infinity`, `nan`.
  - Defer INT8 until Phase 5, where quantization metadata validation is mandatory and unsupported schemes fail loudly.
- **Alternatives rejected:** Treating INT8 as raw untyped bytes (scientifically invalid); starting with CUDA register injection (wrong hardware & scope).

## ADR-005: State Isolation & Weight Preservation
- **Status:** Accepted (aligned with Blueprint §8.6).
- **Context:** Mutating the user's original model invalidates baselines and risks silent corruption.
- **Decision:** Compute SHA-256 of the baseline state before and after every campaign. Clone only the target tensor(s) (or `state_dict` copy) into an isolated working copy per trial, apply fault plan, evaluate, discard copy, and verify original checksum matches. Never overwrite source model files.
- **Tradeoff:** Cloning a single tensor vs. the full model lowers memory cost on 8 GB RAM while preserving strict immutability.

## ADR-006: Non-Finite Values & JSON Serialization Contract
- **Status:** Accepted (Phase 0 gate).
- **Context:** Flipping FP32 exponent bits frequently creates `Inf`/`NaN`. Python's default `json.dumps` allows invalid RFC 8259 `NaN`/`Infinity` tokens, breaking strict parsers and dashboards.
- **Decision:** Serialize all JSON with `allow_nan=False`. Store raw float values alongside explicit `value_class` (`finite`, `subnormal`, `zero`, `pos_inf`, `neg_inf`, `nan`) and `hex_bits` (`0x...`) strings in `FaultEvent` and metric summaries. Track `non_finite_count` and `trial_outcome` explicitly.

## ADR-007: Statistical Reporting — No Universal Reliability Score
- **Status:** Accepted (aligned with Blueprint §9.8 & §10).
- **Context:** Finite fault samples cannot prove zero failure probability, and collapsing disparate metrics hides critical-class degradation.
- **Decision:**
  - Report separate metrics with explicit direction (`higher_is_better` vs. `lower_is_better`).
  - Use **Wilson score intervals** for binomial failure-rate proportions (including exact behavior when observed failures = 0 in `N` trials) and **bootstrap intervals** for skewed continuous degradation distributions where sample size permits.
  - Label every result as `exhaustive`, `sampled`, `estimated`, or `unavailable`.
  - Emit multiple-comparison caveats whenever ranking many layers/tensors.
  - Do **not** invent a single universal reliability score.

## ADR-008: Model Artifact Loading Security
- **Status:** Accepted (Phase 0 gate).
- **Context:** Pickle-based PyTorch `.pt`/`.pth` files can execute arbitrary code during deserialization.
- **Decision:** Prefer `safetensors` and `torch.load(..., weights_only=True)` for user-provided weights. Only built-in official `torchvision` pretrained weights (checksum-verified) are allowed via the framework loader in MVP. Arbitrary untrusted pickle loading is disabled by default.

## ADR-009: Storage — Immutable File Runs First, SQLite in Phase 9
- **Status:** Accepted (Phase 0 gate).
- **Context:** MVP only needs local single-user experiment tracking and JSON/CSV export.
- **Decision:** Store MVP runs as immutable directories (`.bitvigil/runs/<experiment_id>/`) with SHA-256 manifests. Introduce SQLite + SQLAlchemy in Phase 9 to power FastAPI search/pagination/filtering without duplicating large tensors or raw files in the database.
- **Alternatives rejected:** PostgreSQL or MLflow server in MVP (unnecessary operational burden).

## ADR-010: CLI Framework Choice
- **Status:** Accepted (Phase 0 gate — `argparse` for MVP).
- **Context:** Phase 1 needs a lightweight, reliable CLI (`--version`, `doctor`, later `experiment`, `report`, `benchmark`).
- **Decision:** Evaluate standard-library `argparse` (zero extra deps) vs. `typer` (MIT, cleaner UX/help/subcommands). Default recommendation: **`argparse`** for minimal MVP dependency surface (or **`typer`** if user prefers richer CLI formatting).

## ADR-011: Open-Source License — Apache-2.0 (Proposed; Ownership Pending)
- **Status:** **Proposed Apache-2.0 — copyright ownership confirmation still pending before finalizing `LICENSE` attribution or publishing publicly.**
- **Comparison:**

| Criterion | Apache-2.0 *(Blueprint Preferred Candidate)* | MIT |
| :--- | :--- | :--- |
| Permissiveness | Allows commercial & private use, modification, distribution | Allows commercial & private use, modification, distribution |
| Explicit Patent Grant | **Yes** (protects users/contributors; includes patent retaliation clause) | No explicit patent grant |
| Modification Notice | Requires stating significant changes made to files + keeping `NOTICE` | Minimal (copyright & permission notice only) |
| Dependency Compatibility | Compatible with all planned deps (BSD-3-Clause, MIT, BSD, Apache-2.0) | Compatible with all planned deps (BSD-3-Clause, MIT, BSD, Apache-2.0) |
| Legal Overhead | Slightly longer text; standard for engineering/ML infra (PyTorch ecosystem, safetensors, NVBitFI, TorchFI) | Shortest, simplest (FastAPI, Pydantic, MRFI, TensorFI, GoldenEye, ART) |

- **Recommendation:** **Apache-2.0** if BitVigil aims to attract institutional/research/industry contributors and wants explicit patent clarity; **MIT** if maximum simplicity is preferred. Ownership across all team members/contributors must be confirmed before publishing `LICENSE`.

## ADR-012: Zero Telemetry & Local-First Privacy
- **Status:** Accepted (aligned with Blueprint §18.4).
- **Decision:** No telemetry, analytics, or automatic uploads in MVP or core releases. Any future opt-in telemetry would require a separate ADR and explicit human approval.

## ADR-013: Phase 9+ Frontend & API Stack
- **Status:** Deferred (Phase 9).
- **Decision (from Blueprint):** FastAPI + Uvicorn + Pydantic v2 + SQLite backend; React + TypeScript + Vite + Plotly frontend (matching host `node v24.20.0`). Defer component-library choice until Phase 9.
