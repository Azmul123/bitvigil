# Changelog

All notable changes to BitVigil will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning (`0.x` pre-stable).

## [Unreleased]

### Added (Phase 12 — Batch C: Compact Transformer Adapter, Held-Out Selective Protection & Activation Campaigns)
- `WP-12.5`: Compact CPU-only synthetic Transformer adapter (`bitvigil.adapters.transformer`): `CompactTransformerConfig`, `CompactTransformerClassifier` (`nn.TransformerEncoder`, `<50K` params, zero downloads), `build_compact_transformer`, `make_synthetic_token_dataloader`, `PyTorchTransformerAdapter`, and deterministic semantic parameter grouping (`embedding`, `attention_qkv`, `attention_out`, `ffn`, `norm`, `head`, `other`).
- `WP-12.6` (Selective Protection): `SelectiveCheckpointMitigation`, `HeldOutSelectiveProtectionConfig`, and `run_heldout_selective_protection` (`bitvigil.mitigation.selective`). Enforces `discovery_seed != heldout_seed` to prevent leakage, ranks FP32 tensors strictly from discovery trials, compares unprotected vs. selective top-K vs. full-model backup on held-out seeds, and reports memory savings, latency, Wilson CIs, and explicit non-guarantee warnings.
- `WP-12.6` (Activation Campaigns): `ActivationCampaignConfig`, `ActivationTrialRecord`, `ActivationCampaignResult`, `run_activation_campaign`, and `replay_activation_trial` (`bitvigil.campaigns.activation`). Strictly labeled `software_simulated_activation_fault`, probes FP32 activation bounds safely, tracks exact fault locations/events and non-finite outcomes, cleans up all forward hooks in `finally`, verifies original model SHA-256, and reports Wilson & bootstrap uncertainty intervals.
- Tests: `tests/unit/test_transformer_adapter.py` and `tests/scientific/test_selective_and_activation_campaigns.py`.

### Added (Phase 12 — Batch B: Opt-In Plugin Registry)
- `WP-12.2`: Explicit opt-in plugin registry (`bitvigil.plugins`) using `importlib.metadata.entry_points` across six extension groups (`fault_model`, `model_adapter`, `dataset_adapter`, `metric`, `mitigation`, `exporter`).
- Metadata-only discovery (`discover_plugins()`) never imports or executes plugin code; `load_allowed_plugins()` requires explicit allow-listing and validates `PluginManifest`, matching entry-point kind, major `api_version` (`1.x`), and required callable methods.
- Per-plugin error isolation (`loaded`, `skipped_untrusted`, `incompatible`, `invalid`, `failed`, `duplicate`, `missing`) plus `invoke_plugin_safely()`, including guards around `manifest` and interface inspection errors.
- CLI command `bitvigil plugin list [--json]` (metadata-only scan).
- Plugin developer guide (`docs/plugins.md`) and isolated unit tests (`tests/unit/test_plugins.py`).

### Added (Phase 12 — Batch A: Regression Compare, Passport Hydration & Benchmark Guard)
- `WP-12.1`: Reliability regression comparison engine (`bitvigil.analysis.compare`) + CLI `bitvigil campaign compare`. Rejects incomparable runs (`INCOMPARABLE`, exit code `2`) and classifies `IMPROVED` / `UNCHANGED` / `REGRESSED`.
- `WP-12.3`: Hydrated `MissionProfile`, `MitigationResult`, and `ReleaseGateReport` inside `build_passport_from_run_dir()` + CLI flags `--mission-profile`, `--mitigation-report`, `--gate-report` on `bitvigil report export`; added per-trial outcomes, mitigation, and release-gate tables to PDF rendering.
- `WP-12.4`: Benchmark comparability guard (`bitvigil.bench.compare.validate_benchmark_pair`) + CLI `bitvigil benchmark validate-pair`.
- Fixed stale `README.md` intro wording ("planned open-source" → "open-source").

### Planned / Audited (Phase 12 — Advanced Research & Ecosystem)
- Independently re-verified Phases 1–11 (`50` source files / `5,617` LOC, `67` passing tests, `9` manifests / `68` checksums OK).
- Added Phase 12 audit and prioritized work-package plan (`docs/phase12-research-plan.md`, `phase12-architecture.md`, `phase12-benchmark-strategy.md`, `phase12-compatibility-matrix.md`, `phase12-validation-report.md`).
- Historical note: All CPU-safe Phase 12 work packages (`WP-12.1`–`WP-12.6`) are now implemented above; `WP-12.7` (large LLMs, ONNX/TF, GPU FI, hosted portal) remains deferred.

### Added (Phase 11 — Open-Source Release Preparation)
- GitHub repository templates (`.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `feature_request.yml`) and `.github/dependabot.yml`.
- Added `studio` Node/TypeScript/Vite build job to `.github/workflows/ci.yml`.
- Release preparation checklist and local audit summary (`docs/release-checklist.md`).

### Added (Phase 10 — Python SDK, Full CLI & BitVigil Bench)
- Stabilized lazy top-level SDK exports (`bitvigil.Experiment`, `CampaignConfig`, `BaselineConfig`, `MissionProfile`, `run_campaign`, `evaluate_release_gate`, `build_passport`, `export_passport`).
- BitVigil Bench (`bitvigil.bench.recipes`): `BenchmarkRecipe` schema, `discover_recipes`, `load_recipe`, `run_recipe`, and comparability rules (`benchmarks/README.md`).
- Two versioned benchmark recipes (`synthetic_smoke_v1.yaml` and `mobilenetv3_imagenette320_stratified_v1.yaml`).
- CLI commands: `bitvigil benchmark list` and `bitvigil benchmark run`.
- Runnable Python SDK demo (`examples/quickstart/sdk_demo.py`) and integration tests (`test_bench_sdk.py`).

### Added (Phase 9 — FastAPI + SQLite & React Studio)
- SQLite metadata store (`bitvigil.api.db`, SQLAlchemy 2.0; stores run indexes only, zero raw weights).
- Versioned FastAPI backend (`bitvigil.api.app`): `/health`, `/api/v1/models`, `/api/v1/experiments`, `/api/v1/experiments/{id}`, `/api/v1/experiments/{id}/passport`, `/api/v1/experiments/validate`, `/api/v1/faults/inspect-fp32`, `/api/v1/faults/inspect-int8` with path-traversal protection and localhost-only CORS.
- CLI command `bitvigil api serve`.
- React + TypeScript + Vite BitVigil Studio (`apps/studio/`): Overview & Campaigns, Models, and FP32 Bit Inspector calling the live API (zero fake data, zero science logic in TypeScript).
- Optional `api` dependency extra (`fastapi`, `sqlalchemy`, `uvicorn`) in `pyproject.toml`.
- Integration tests (`test_api.py`).

### Added (Phase 8 — Reliability Passport)
- `ReliabilityPassport` schema covering all 18 Blueprint §13.2 sections, `build_passport`, `build_passport_from_run_dir`, and `export_passport` (`bitvigil.reports.passport`).
- ReportLab PDF generator + strict RFC 8259 JSON + LF-safe `passport_manifest.sha256` (no raw model weights, no certification badges).
- Optional `passport` dependency extra (`reportlab>=4.0,<5.0`) in `pyproject.toml`.
- CLI command `bitvigil report export --run-dir <dir> --output-dir <dir> [--format all|json|pdf]`.
- Integration tests (`test_passport.py`).

### Added (Phase 7 — Mission-Aware Profiles & Release Gate)
- `MissionProfile` schema (`bitvigil.mission.profile`) for user-defined thresholds and minimum evidence rules.
- Deterministic Release Gate evaluator (`bitvigil.gates.evaluator`) emitting `PASS`, `FAIL`, or `INSUFFICIENT_EVIDENCE` with criterion-level explanations, Wilson bound checks, precedence rules (`FAIL` > `INSUFFICIENT_EVIDENCE` > `PASS`), and non-certification warnings.
- Unit tests (`test_gates.py`) covering all three outcomes.

### Added (Phase 6 — Protection & Mitigation Lab)
- `Mitigation` ABC, `MitigationResult`, `MitigationOverhead`, and `benchmark_mitigation` (`bitvigil.mitigation`).
- Four honest baseline strategies with explicit limitation disclosures: `ChecksumDetectionMitigation` (detects only), `CheckpointRollbackMitigation` (memory-measured restore), `FiniteValueClampMitigation` (catches NaN/Inf/out-of-range only), and `DualOutputConsistencyMitigation` (measures 2x latency & correlated-failure limitation).
- Directional `compute_recovery_fraction` `(P - U) / (B - U)` with safe zero-denominator handling.
- Scientific tests (`test_mitigation.py`).

### Added (Phase 5 — INT8 & Advanced Fault Models)
- Explicit INT8/UINT8 quantization metadata validation (`INT8QuantizationSpec`, `UnsupportedQuantizationError`) and bit-flip inspection/injection (`bitvigil.faults.int8`) covering symmetric/asymmetric, per-tensor/per-channel schemes with dequantized FP32 values and deltas.
- Consecutive burst bit-flip fault model (`BurstBitFlipFaultModel` in `bitvigil.faults.advanced`).
- Temporary forward-hook activation fault simulation (`run_with_activation_faults` in `bitvigil.faults.activation`), strictly distinguished from parameter faults (`software_simulated_activation_fault`) with guaranteed hook removal and SHA-256 verification.
- CLI command `bitvigil fault inspect-int8`.
- Unit (`test_int8.py`) and scientific (`test_advanced_faults.py`) tests.

### Added (Phase 4 — Campaigns, Statistics & MVP)
- Statistical evidence engine (`bitvigil.statistics.summary`): Wilson score binomial CIs (with explicit zero-failure-in-N warning), empirical quantiles + percentile bootstrap mean CIs, per-tensor layer vulnerability summaries, and multiple-comparison caveats. No universal reliability score.
- Multi-trial campaign runner (`bitvigil.campaigns.runner`) supporting `uniform_random`, `layer_restricted`, `stratified_by_layer`, and `no_fault` strategies with `SeedSequence` per-trial seeding, graceful cancellation, single-clone memory management, and source SHA-256 verification.
- Cross-platform LF-safe JSON + CSV export bundle writer (`bitvigil.storage.export`) with `manifest.sha256` (`trials.csv`, `fault_events.csv`, `summary.json`, etc.).
- `CampaignConfig` schema (`bitvigil.config.campaign`) and CLI commands (`bitvigil campaign run`, `campaign list`, `campaign show`).
- Quickstart configs and walkthrough (`examples/quickstart/`).
- Unit (`test_statistics.py`) and integration (`test_campaigns.py`) tests.
- Cleaned up unused `torchvision.*` mypy override and added `scipy`/`scipy.*` override.

### Added (Phase 3 — Deterministic FP32 Fault-Injection Engine)
- IEEE 754 binary32 bit inspection and manipulation (`bitvigil.faults.fp32`): sign/exponent/fraction classification, subnormal/zero/`Inf`/`NaN` handling, hex formatting, strict RFC 8259 JSON-safe value encoding.
- `FaultModel`, `PlannedFault`, `FaultPlan`, `FaultEvent`, `DeterministicBitFlipFaultModel`, `RandomBitFlipFaultModel`, and `AdditivePerturbationFaultModel` (`bitvigil.faults.models`).
- Isolated cloned-state injection engine (`bitvigil.injection.engine`) writing raw 32-bit `int32` bit patterns (preserving exact signaling NaN payloads) strictly to eligible `torch.float32` parameters, with readback assertion and source SHA-256 verification before and after injection.
- Single-trial execution, directional comparison (`D_abs`, `D_rel`, retention, non-finite counts), and exact `FaultPlan` replay (`bitvigil.faults.replay`).
- `FaultTrialConfig` schema (`bitvigil.config.fault`) and CLI commands (`bitvigil fault inspect-fp32`, `fault run`, `fault replay`).
- Unit (`test_fp32.py`), scientific toy-model (`test_fault_toy_models.py`), and MobileNetV3-Small integration (`test_fault_mobilenet.py`) tests.
- Fixed circular import (`config/__init__.py`, `faults/__init__.py`) and sNaN payload quieting during injection.

### Added (Phase 2 — Model & Dataset Onboarding)
- Model metadata registry (`mobilenet_v3_small` `IMAGENET1K_V1`, 9.8 MB, official PyTorch URL & license notes).
- Canonical tensor manifest & SHA-256 immutability verification (`bitvigil.models.manifest`).
- Safe weight-only loading (`safetensors` and `torch.load(..., weights_only=True)` in `bitvigil.models.loading`).
- Modular `ModelAdapter` & `DatasetAdapter` interfaces, `PyTorchCNNAdapter`, `SyntheticClassificationDatasetAdapter`, and `ImageFolderSynsetDatasetAdapter` (rejects unmapped folders to prevent silent class mismatch).
- Classification baseline evaluation (`bitvigil.metrics.classification`) with explicit non-finite logit tracking and strict RFC 8259 JSON artifact output (`bitvigil.baseline`).
- Validated `BaselineConfig` / `BaselineRunResult` Pydantic v2 schemas (`bitvigil.config.baseline`).
- CLI commands: `bitvigil model inspect` and `bitvigil baseline run`.
- Unit and integration tests covering manifests, checksums, safe loading, adapters, reproducibility, and non-finite logit tracking.

### Added (Phase 1 — Repository & Core Foundation)
- Single-package `src/bitvigil/` layout managed by `pyproject.toml` (`bitvigil 0.1.0.dev0`).
- Local Git repository initialized on `main` (no remote configured yet).
- Environment diagnostics module (`bitvigil.provenance.environment`) capturing real Python, OS, CPU, RAM, disk, CUDA availability, and dependency versions with zero telemetry.
- Safe I/O helpers (`bitvigil.utils.io`): `load_yaml_safe` (`yaml.safe_load`) and `dump_json_strict` (`allow_nan=False`).
- Minimal `argparse` CLI: `bitvigil --version` and `bitvigil doctor [--json]`.
- Unit tests (`tests/unit/`), `ruff`, `mypy` (strict), and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- Open-source governance docs (`README.md`, proposed `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, `SUPPORT.md`, `ROADMAP.md`, `CHANGELOG.md`).

### Notes
- Fault injection, model/dataset onboarding, campaigns, statistical analysis, protection lab, mission gates, Reliability Passport, API, and Studio are **not yet implemented**.
- Proposed license: Apache-2.0 (copyright ownership confirmation pending).
