# BitVigil — Scientific Remediation Batch A Report

> **Date:** 27 December 2026 | **Version:** `bitvigil 0.1.0.dev0`
> **Scope:** Strictly `F-SCI-01` through `F-SCI-10` from [scientific-validation-audit.md](scientific-validation-audit.md). Architecture, packaging, security, and governance findings were intentionally **not** modified in this batch.

---

## 1. Final Verification Summary

| Check | Command | Result |
| :--- | :--- | :--- |
| Lint | `ruff check src tests examples/quickstart/sdk_demo.py` | `All checks passed!` (exit `0`) |
| Format | `ruff format --check src tests examples/quickstart/sdk_demo.py` | `82 files already formatted` (exit `0`) |
| Type check | `mypy src/bitvigil` | `Success: no issues found in 58 source files` (exit `0`) |
| Tests (all markers) | `pytest -m "unit or integration or scientific or perf"` | **`88 passed, 1 warning in 48.08s`** (exit `0`; `0` `@pytest.mark.perf` tests; `StarletteDeprecationWarning` on `httpx`) |
| INT8 CLI check | `bitvigil fault inspect-int8 --raw-int 1 --bit 7 --dtype int8 --scale 0.1 --zero-point 0` | `Dequantized: 0.1 -> -12.7`, `Delta (FP32): -12.8` (exit `0`) |

---

## 2. Verified Fixes (`F-SCI-01` through `F-SCI-10`)

### `F-SCI-01` — Campaign `target_tensors` comparability *(VERIFIED FIXED)*
- **Root cause:** `compare_campaign_runs()` compared `strategy`, budgets, and dataset hashes, but never compared `config.target_tensors`.
- **Changed files:** `src/bitvigil/analysis/compare.py`, `tests/unit/test_regression_compare.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Added normalized (deduplicated, sorted) `target_tensors` check with `blocking=True` whenever either run uses `layer_restricted`/`stratified_by_layer` or declares `target_tensors`. Updated `_write_fake_run()` fixture in `test_regression_compare.py` to populate `target_tensors`.
- **Regression test:** `test_fsci01_target_tensors_mismatch_is_incomparable`.
- **Before → After:** Comparing `mvp-mobilenetv3-stratified-sample` against a copy with `target_tensors=["classifier.3.weight"]` previously returned `comparable=True, verdict="UNCHANGED"` → now returns `comparable=False, verdict="INCOMPARABLE"` with blocking mismatch reason citing `target_tensors`.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-02` — Opposite `accuracy_delta_abs` sign & failure boundary operator *(VERIFIED FIXED — intentional behavior alignment)*
- **Root cause:** `campaigns/activation.py` computed `F - B` (negative = degradation) while `campaigns/runner.py` & `faults/replay.py` computed `B - F` (positive = degradation). `runner.py` used `>` while `activation.py` and `selective.py` used `>=`.
- **Changed files:** `src/bitvigil/campaigns/activation.py`, `src/bitvigil/campaigns/runner.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Standardized `accuracy_delta_abs = round(baseline.accuracy - metrics.accuracy, 6)` (positive = degradation) in `run_activation_campaign()` and `replay_activation_trial()`. Standardized failure threshold check to `>=` in `campaigns/runner.py:263` (matching `activation.py` and `selective.py`).
- **Intentional output change:** Activation campaign `accuracy_delta_abs` now uses `B - F` (matching parameter campaigns, Passport, Release Gate, and `compare_campaign_runs`). Parameter campaign trials with `accuracy_delta_abs == degradation_threshold` now classify as failures (`>=`).
- **Regression test:** `test_fsci02_and_fsci07_activation_sign_and_warnings`.
- **Before → After:** Activation trial with `base=0.5, faulted=0.4375` emitted `delta_abs=-0.0625` → now emits `+0.0625` (`baseline - faulted`).
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-03` — Shared `call_counts` across multiple activation hooks *(VERIFIED FIXED)*
- **Root cause:** `run_with_activation_faults()` stored a single `call_counts[cfg.target_module_name]` shared across all hooks targeting the same module.
- **Changed files:** `src/bitvigil/faults/activation.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Replaced shared dictionary with per-hook closure counter (`hook_call_count = 0; nonlocal hook_call_count`).
- **Regression test:** `test_fsci03_independent_hook_call_counters`.
- **Before → After:** Two `ActivationFaultConfig`s on the same module with `only_call_index=0` emitted `1` event (second hook silently skipped) → now emit `2` events, both with `call_index=0`.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-04` — `replay_fault_plan()` mislabels deterministic plans as `mode="no_fault"` *(VERIFIED FIXED)*
- **Root cause:** `replay_fault_plan()` set `mode="random_bit_flip" if plan.sampling_label == "sampled" else "no_fault"`.
- **Changed files:** `src/bitvigil/faults/replay.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Mapped `"no_fault"` → `"no_fault"`, `"sampled"` → `"random_bit_flip"`, `"deterministic"` + `"bit_flip"` → `"deterministic_bit_flip"` (with `targets=list(plan.targets)`), and `"deterministic"` + `"additive_perturbation"` → `"additive_perturbation"` (with `targets=list(plan.targets)`).
- **Regression test:** `test_fsci04_deterministic_replay_preserves_mode_and_targets`.
- **Before → After:** Replaying a deterministic plan stored `config.mode="no_fault"` despite injecting `1` fault → now stores `config.mode="deterministic_bit_flip"` and preserves `config.targets`.
- **Verification:** Passed in full `pytest` (`88 passed`) and `mypy` (`0` issues).

### `F-SCI-05` — `ImageFolderSynsetDatasetAdapter` metadata-only hash *(VERIFIED FIXED)*
- **Root cause:** `_prepare()` hashed `rel_path | mapped_label | st_size`, missing same-size image replacements or pixel corruptions.
- **Changed files:** `src/bitvigil/adapters/datasets.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Computed streaming SHA-256 over raw image bytes (`65536`-byte chunks) for each selected file and folded the hex digest into `dataset_sha256`.
- **Intentional output change:** Previously generated `ImageFolder` `dataset_sha256` values will differ from new runs because the digest now binds actual image content rather than byte size.
- **Regression test:** `test_fsci05_imagefolder_hash_detects_same_size_pixel_change`.
- **Before → After:** Identical-size black vs. white BMP produced identical hash `3c496d81a135...` → now produce distinct SHA-256 digests.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-06` — Duplicate `bit_indices` silently XOR-canceling *(VERIFIED FIXED)*
- **Root cause:** `apply_bit_flips_uint32()`, `inspect_int8_bit_flip()`, `ActivationFaultConfig`, and `PlannedFault` did not reject duplicate bit indices inside a single flip list.
- **Changed files:** `src/bitvigil/faults/fp32.py`, `src/bitvigil/faults/int8.py`, `src/bitvigil/faults/activation.py`, `src/bitvigil/faults/models.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Added duplicate-index checks raising `ValueError("Duplicate bit index ... would silently cancel via XOR.")` in all four validators/helpers. (Double-flip involution across two separate calls remains fully supported.)
- **Regression test:** `test_fsci06_duplicate_bit_indices_rejected`.
- **Before → After:** `apply_bit_flips_uint32(1.0, [30, 30])` returned `0x3f800000` (no-op) and INT8 `[7, 7]` returned `1 -> 1` → now all four paths fail loudly.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-07` — Activation batch-scope & multi-tensor attribution warnings *(VERIFIED FIXED)*
- **Root cause:** Activation campaign summaries reused `"untested parameters"` text and omitted disclosure of single-batch `only_call_index` dilution. `summarize_campaign_trials()` lacked a multi-value attribution caveat when `values_per_trial > 1`.
- **Changed files:** `src/bitvigil/campaigns/activation.py`, `src/bitvigil/statistics/summary.py`, `src/bitvigil/campaigns/runner.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Replaced `"untested parameters"` with `"untested activation elements"` and appended explicit single-batch dilution warning when `only_call_index is not None`. Added optional `multi_value_attribution: bool = False` (backward compatible) to `summarize_campaign_trials()`, passed as `cfg.values_per_trial > 1` from `CampaignRunner`.
- **Regression test:** `test_fsci02_and_fsci07_activation_sign_and_warnings`.
- **Before → After:** Neither caveat appeared in warnings → both explicit warnings now appear whenever applicable.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-08` — Negative seed aliasing & CI overlap warning *(VERIFIED FIXED)*
- **Root cause:** `CampaignConfig.seed` allowed negative integers which `abs(master_seed)` aliased to positive seeds (`-42 == +42`). `compare_campaign_runs()` issued point-estimate verdicts without noting overlapping Wilson failure-rate intervals.
- **Changed files:** `src/bitvigil/config/campaign.py`, `src/bitvigil/analysis/compare.py`, `tests/unit/test_regression_compare.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Enforced `seed: int = Field(default=42, ge=0)` in `CampaignConfig`. Added non-blocking `"Uncertainty overlap: ..."` warning to `compare_campaign_runs()` whenever `verdict in ("IMPROVED", "REGRESSED")` and the two Wilson failure-rate intervals overlap.
- **Intentional input constraint:** Negative `seed` values in `CampaignConfig` are now rejected with `ValidationError`.
- **Regression test:** `test_fsci08_negative_seed_rejected_and_ci_overlap_warning`.
- **Before → After:** `CampaignConfig(..., seed=-42)` succeeded and aliased `+42`; overlapping CIs produced no warning → negative seed rejected and overlap warning emitted.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-09` — Passport `tested_scope` hardcoded FP32 parameter wording *(VERIFIED FIXED)*
- **Root cause:** `build_passport()` and `build_passport_from_run_dir()` hardcoded `"Software-simulated FP32 parameter faults on ..."` regardless of `fault_mechanism`.
- **Changed files:** `src/bitvigil/reports/passport.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Added `_format_mechanism_scope(fault_mechanism, model_id)` and used it in both `build_passport()` and `build_passport_from_run_dir()`.
- **Regression test:** `test_fsci09_passport_tested_scope_matches_fault_mechanism`.
- **Before → After:** Activation-fault run produced `"Software-simulated FP32 parameter faults on 'mobilenet_v3_small'"` → now produces `"Software-simulated activation faults on 'mobilenet_v3_small'"`.
- **Verification:** Passed in full `pytest` (`88 passed`).

### `F-SCI-10` — INT8 float64 vs. float32 dequantization consistency & display *(VERIFIED FIXED)*
- **Root cause:** `dequantize_int8_value()` computed in Python `float64` while `dequantize_int8_tensor()` computed in `torch.float32`, and CLI printed raw float64 repr (`-12.700000000000001`).
- **Changed files:** `src/bitvigil/faults/int8.py`, `src/bitvigil/cli.py`, `tests/scientific/test_scientific_remediation_batch_a.py`.
- **Exact correction:** Updated `dequantize_int8_value()` and `dequantized_delta` to compute in IEEE 754 `np.float32` matching `dequantize_int8_tensor()`. Formatted CLI `Dequantized` and `Delta (FP32)` with `:.6g` / `:+.6g`.
- **Regression test:** `test_fsci10_int8_scalar_matches_tensor_float32_dequantization`.
- **Before → After:** Scalar inspection printed `0.1 -> -12.700000000000001` (float64) → now matches `dequantize_int8_tensor()` exactly in FP32 and displays cleanly (`0.1 -> -12.7`, `Delta (FP32): -12.8`).
- **Verification:** Passed in full `pytest` (`88 passed`) and CLI check.

---

## 3. Unresolved Findings (Intentionally Out of Scope for Batch A)

No `F-SCI-*` findings remain unresolved. The following non-scientific findings from [release-blockers.md](release-blockers.md) remain **open** and untouched awaiting subsequent approval:

- **Architecture / Packaging:** `F-ARCH-01` (sdist missing `tests/`, `benchmarks/`, `examples/`, `docs/`), `F-ARCH-02` (eager CLI imports), `F-ARCH-03` (`pyproject.toml` URLs/classifiers/mypy version), `F-ARCH-04` (`Experiment.export_passport` `mitigation_results`), `F-ARCH-05` (Studio API base URL & `NaN` input), `F-ARCH-06` (ReportLab XML escaping & layer truncation note), `F-ARCH-07` (CSV string types in hydrated Passport), `F-ARCH-08` (CI `sdk_demo.py`/wheel/`perf` marker).
- **Security / Governance / Docs:** `F-SEC-01..07`, `F-DOC-01..05` (`LICENSE` placeholder, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, Git identity/remote/CI, `bitvigil doctor` stale scope line, `manifest.sha256` verification in loaders, `MetadataStore.close()`, loopback host guard, `pip-audit`).
- **Existing warning:** `StarletteDeprecationWarning` (`httpx` → `httpx2`) in `tests/integration/test_api.py`.

*Note on saved `.bitvigil/` artifacts:* Existing saved Phase 2–4 artifacts were not rewritten; note that `F-SCI-05` changes how future `ImageFolder` runs compute `dataset_sha256`, so new `ImageFolder` runs should not be compared directly against pre-Batch-A metadata-hashed digests without documenting the change.
