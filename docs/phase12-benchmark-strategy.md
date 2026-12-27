# BitVigil — Phase 12 Public Benchmark Strategy

> **Core Rule:** Never merge or rank incomparable experiments in a single table or leaderboard. Every benchmark result must carry full provenance and uncertainty.

---

## 1. Required Benchmark Metadata (Mandatory Schema)

Every contributed benchmark result bundle must record:
1. `recipe_id` and `schema_version` (referencing a versioned YAML in `benchmarks/recipes/`).
2. `bitvigil_version`, `python_version`, `torch_version`, `numpy_version`, `scipy_version`.
3. `hardware_tier` & host details (OS, CPU model/cores, RAM, GPU/CUDA if any).
4. `model_id`, `weights_source`, `model_sha256`, `total_parameters`, `dtypes`.
5. `dataset_name`, `split`, `sample_count`, `preprocessing`, `dataset_sha256`, `license_notes`.
6. `fault_mechanism` (strictly distinguishing `software_simulated_parameter_fault`, `software_simulated_int8_parameter_fault`, `software_simulated_activation_fault`, and future hardware FI).
7. Fault budget (`strategy`, `num_trials`, `values_per_trial`, `bits_per_value`, `bit_field`, `target_tensors`, `degradation_threshold`, `seed`).
8. Statistical outputs (`accuracy_delta_stats` + bootstrap CI, `failure_rate` + Wilson CI, `non_finite_trial_count`, `sampling_label`).
9. Artifact integrity (`manifest.sha256` over raw LF UTF-8 bytes).

---

## 2. Comparability Rules (Enforced by `WP-12.4`)

Two runs are **directly comparable** only when ALL of the following match:
- Same `dataset_sha256` and `preprocessing`.
- Same `fault_mechanism`, `strategy`, `values_per_trial`, `bits_per_value`, and `bit_field`.
- Same `degradation_threshold` and `confidence_level`.
- Compatible `num_trials` (or explicitly flagged if sample sizes differ).
- Same `model_sha256` (for regression replay) OR explicitly marked *model-version comparison* (`model_v1` vs. `model_v2`).

Hardware differences (CPU vs. GPU, x86 vs. ARM) **always** emit a timing/floating-point comparability warning.

---

## 3. Contribution & Validation Workflow

1. Author opens PR adding recipe YAML under `benchmarks/recipes/<name>_v1.yaml` (no raw datasets, no private weights, license explicitly stated).
2. Automated CI validates YAML safety (`yaml.safe_load`), Pydantic `BenchmarkRecipe` schema, and executes a fast synthetic smoke test.
3. Optional external result submissions include only lightweight JSON/CSV artifacts + `manifest.sha256` (never `.pth` weights or licensed images).
4. Reviewers verify provenance, uncertainty bounds, honest zero-failure wording, and hardware/license disclosures.

---

## 4. Benchmark Tiers (Honest Resource Labeling)

| Tier | Target Hardware | Example Workload |
| :--- | :--- | :--- |
| **`cpu_only_8gb`** | Ordinary laptop (4C/8T, 8 GB RAM, no GPU) | `mobilenet_v3_small` (100–300 Imagenette2-320 images, 12–50 trials); tiny synthetic Transformer |
| **`cpu_16gb_plus`** | Workstation CPU (8+ cores, 16–32 GB RAM) | `resnet18` / full Imagenette2-320 val (3,925 images); small pretrained DistilBERT/TinyBERT |
| **`gpu_cuda`** | Linux + NVIDIA GPU (future external contributors) | Larger vision/Transformer models; optional NVBitFI hardware bridge |
