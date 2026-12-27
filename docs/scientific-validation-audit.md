# BitVigil — Scientific Validation Audit

> **Audit Date:** 27 December 2026 | **Audited Version:** `bitvigil 0.1.0.dev0`

## Verified Strengths (Evidence-Backed)

1. **IEEE 754 binary32 precision & sNaN preservation (`src/bitvigil/faults/fp32.py`, `injection/engine.py`):** Exact sign (`31`), exponent (`23..30`), and fraction (`0..22`) handling; `bool` rejected as bit index; subnormal/zero/`pos_inf`/`neg_inf`/`nan` classified correctly; raw `torch.int32` read/write preserves exact signaling NaN payloads; readback verification assertion prevents silent injection failures.
2. **INT8 quantization honesty (`src/bitvigil/faults/int8.py`):** Requires explicit `dtype`, `scheme`, `scale`, `zero_point`, and `axis` (fails loudly with `UnsupportedQuantizationError`); verifies per-channel shape alignment and readback.
3. **Model cloning & immutability (`src/bitvigil/models/manifest.py`, `injection/engine.py`):** Canonical SHA-256 hashes tensor name, shape, dtype, little-endian raw bytes (including `bfloat16`); source SHA-256 checked before injection and re-checked in `finally`.
4. **Statistical honesty (`src/bitvigil/statistics/summary.py`, `gates/evaluator.py`):** Wilson score CIs and percentile bootstrap mean CIs are implemented cleanly; `0` observed failures explicitly warns it does **not** prove zero risk and reports the upper Wilson bound; Release Gate returns `INSUFFICIENT_EVIDENCE` (not `PASS`) when `successes == 0` and Wilson upper bound exceeds threshold; no fabricated universal reliability score exists.
5. **Held-out selective protection anti-leakage (`src/bitvigil/mitigation/selective.py`):** `discovery_seed == heldout_seed` is rejected loudly by Pydantic validator; tensors are ranked strictly from discovery trials before held-out plans are generated; memory savings and limitations are honestly reported.
6. **Saved experiment integrity:** Re-hashing all `9` manifests (`68` files) under `.bitvigil/` yielded **`0` mismatches**.

---

## Scientific Findings

### F-SCI-01 — `compare_campaign_runs()` omits `target_tensors` comparability check
- **Severity:** High
- **File/module affected:** `src/bitvigil/analysis/compare.py:145-240` (and `src/bitvigil/bench/compare.py`)
- **Evidence:** Checks `dataset_sha256`, `preprocessing`, `fault_mechanism`, `strategy`, `values_per_trial`, `bits_per_value`, `bit_field`, `degradation_threshold`, and `confidence_level`, but never compares `config.target_tensors`.
- **Why it matters:** Two `layer_restricted` or `stratified_by_layer` campaigns targeting **completely different layers** (e.g., `features.0.0.weight` vs. `classifier.3.weight`) are falsely declared `comparable = True` and assigned `IMPROVED`/`REGRESSED`.
- **Recommended correction:** Add a blocking `target_tensors` check (sorted/normalized list equality) whenever `strategy` is `layer_restricted` or `stratified_by_layer`.
- **Blocks public release:** **Yes** (misleading regression/benchmark verdicts).

### F-SCI-02 — Opposite `accuracy_delta_abs` sign & inconsistent failure operator (`>` vs `>=`)
- **Severity:** High
- **File/module affected:** `src/bitvigil/campaigns/runner.py:263, 293`, `src/bitvigil/faults/replay.py:87`, `src/bitvigil/campaigns/activation.py:224-227`, `src/bitvigil/mitigation/selective.py:289, 375, 380, 385`
- **Evidence:**
  - Parameter campaigns (`runner.py`, `replay.py`): `accuracy_delta_abs = B - F` (**positive = degradation**), failure check uses `>` (`delta > threshold`).
  - Activation campaigns (`activation.py`): `accuracy_delta_abs = F - B` (**negative = degradation**), failure check uses `>=` (`degradation >= threshold`).
  - Selective protection (`selective.py`): failure check uses `>=`.
- **Why it matters:** Same field name (`accuracy_delta_abs`) has **opposite signs** across modules, creating high risk of misinterpretation when feeding activation campaign summaries into comparisons, plots, or Release Gates. Boundary equality (`delta == threshold`) classifies inconsistently.
- **Recommended correction:** Standardize sign semantics across all runners (either rename activation field to `accuracy_change_signed` or adopt `B - F` everywhere with clear docstrings) and unify threshold operator (`>=` or `>` explicitly documented).
- **Blocks public release:** **Yes** (scientific API inconsistency).

### F-SCI-03 — Shared `call_counts` counter across multiple activation hooks on the same module
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/faults/activation.py:90-98`
- **Evidence:** `call_counts: dict[str, int] = {cfg.target_module_name: 0 for cfg in configs}` shares one integer per module name; each hook increments `call_counts[cfg.target_module_name] += 1`.
- **Why it matters:** If a caller passes two `ActivationFaultConfig` objects targeting the same module with `only_call_index=0`, the first hook executes and increments count to `1`, causing the second hook to skip call `0` silently.
- **Recommended correction:** Track call counts per hook instance (local `nonlocal call_idx` inside `_make_hook`) rather than a shared module-name dict.
- **Blocks public release:** No (single-config campaigns unaffected), fix before `v0.1.0`.

### F-SCI-04 — `replay_fault_plan()` mislabels deterministic plans as `mode="no_fault"`
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/faults/replay.py:255-262`
- **Evidence:** `mode="random_bit_flip" if plan.sampling_label == "sampled" else "no_fault"`.
- **Why it matters:** When replaying a saved `deterministic` `FaultPlan`, the persisted `config.json` falsely records `mode: "no_fault"` even though faults were injected via `plan_override`.
- **Recommended correction:** Map `"deterministic"` → `"deterministic_bit_flip"` (or `"additive_perturbation"` based on `plan.fault_kind`) and preserve `targets=plan.targets` inside `FaultTrialConfig`.
- **Blocks public release:** No (provenance correctness fix recommended before `v0.1.0`).

### F-SCI-05 — `ImageFolderSynsetDatasetAdapter` hashes metadata only, not image bytes
- **Severity:** Medium
- **File/module affected:** `src/bitvigil/adapters/datasets.py:229-236`
- **Evidence:** `hasher.update(f"{rel_path}|{mapped_label}|{stat.st_size}\n".encode())`.
- **Why it matters:** Replacing an image file with corrupted or altered content of the same filename and exact byte length produces the same `dataset_sha256`.
- **Recommended correction:** Hash file bytes for subsets (CPU cost is small for 100–500 images), or explicitly label the field `dataset_metadata_sha256` with a disclosure.
- **Blocks public release:** No (disclose or fix before `v0.1.0`).

### F-SCI-06 — Duplicate `bit_indices` silently XOR-cancel each other
- **Severity:** Low
- **File/module affected:** `src/bitvigil/faults/fp32.py:111-121`, `src/bitvigil/faults/int8.py:163-164`, `src/bitvigil/faults/activation.py:40-46`
- **Evidence:** Applying `bit_indices=[30, 30]` XORs bit 30 twice, resulting in a silent no-op.
- **Why it matters:** A misconfigured multi-bit test may report a fault event with `before_hex == after_hex`.
- **Recommended correction:** Reject duplicate indices in `bit_indices` (unless explicitly opted into toggle semantics).
- **Blocks public release:** No.

### F-SCI-07 — Single-batch activation fault scope (`only_call_index=0`) & multi-tensor attribution caveat
- **Severity:** Low
- **File/module affected:** `src/bitvigil/campaigns/activation.py:40`, `src/bitvigil/campaigns/runner.py:296-299`
- **Evidence:** Default `only_call_index=0` faults only the first batch while later batches run clean, diluting dataset-wide accuracy delta by `batch_size / dataset_size`. In multi-value parameter campaigns (`values_per_trial > 1`), `runner.py` attributes the full trial degradation to every touched tensor equally.
- **Why it matters:** Users could misread diluted activation deltas or multi-tensor rankings as per-tensor causal impact.
- **Recommended correction:** Document both caveats clearly in `ActivationCampaignResult.summary.warnings` and `LayerVulnerabilitySummary`.
- **Blocks public release:** No.

### F-SCI-08 — `compare_campaign_runs()` uses point-estimate tolerance without uncertainty check; `abs(master_seed)` collision
- **Severity:** Low
- **File/module affected:** `src/bitvigil/analysis/compare.py:288-332`, `src/bitvigil/campaigns/runner.py:132`
- **Evidence:** Tiny differences (`> 1e-6`) flip verdict to `IMPROVED`/`REGRESSED` even when Wilson CIs strongly overlap. `_derive_trial_seed` uses `abs(master_seed)`, so `-42` and `+42` produce identical trial seeds.
- **Why it matters:** Small sampled noise can trigger false-positive regression verdicts; negative seeds alias positive seeds.
- **Recommended correction:** Add non-blocking overlap warning when Wilson/bootstrap CIs overlap; enforce `seed >= 0` in `CampaignConfig` (matching `ActivationCampaignConfig`).
- **Blocks public release:** No.

### F-SCI-09 — `tested_scope` in `build_passport_from_run_dir()` hardcodes FP32 parameter wording
- **Severity:** Low
- **File/module affected:** `src/bitvigil/reports/passport.py:338-341`
- **Evidence:** Hardcodes `f"Software-simulated FP32 parameter faults on '{mm['model_id']}'"` regardless of `sm_wrap["fault_mechanism"]`.
- **Why it matters:** Future Passports built from non-FP32/activation runs would mislabel their scope.
- **Recommended correction:** Interpolate `sm_wrap["fault_mechanism"]` explicitly.
- **Blocks public release:** No.

### F-SCI-10 — Minor float64 vs. float32 dequantization note in INT8 inspection
- **Severity:** Low
- **File/module affected:** `src/bitvigil/faults/int8.py:137-139, 198`
- **Evidence:** `bitvigil fault inspect-int8 --raw-int 1 --bit 7 --dtype int8 --scale 0.1 --zero-point 0` emitted `Dequantized: 0.1 -> -12.700000000000001` (exact Python `float64` repr of `-127 * 0.1`), while `dequantize_int8_tensor` computes in `torch.float32`.
- **Why it matters:** Cosmetic display artifact and tiny sub-ULP rounding difference vs. tensor path.
- **Recommended correction:** Format display strings cleanly (e.g., `:.6g`) or compute inspection values using documented FP32/FP64 convention.
- **Blocks public release:** No.
