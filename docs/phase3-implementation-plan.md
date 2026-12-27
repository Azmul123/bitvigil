# BitVigil — Phase 3 Implementation Plan (Deterministic FP32 Fault-Injection Engine)

> **Status:** Proposed plan only. **Do not implement until approved.**

---

## 1. Goal & Scope

Build a scientifically exact, isolated, replayable **software-simulated FP32 parameter bit-flip and perturbation engine** targeting cloned PyTorch model states (`MobileNetV3-Small` and deterministic toy models).

### Explicitly In Scope (Phase 3)
1. **IEEE 754 binary32 bit utilities** (`src/bitvigil/faults/fp32.py`):
   - Explicit little-endian `uint32` view (`bit_index ∈ [0, 31]`; LSB = `0`, fraction = `0..22`, exponent = `23..30`, sign = `31`).
   - Exact bit-flip via XOR (`bits ^ (1 << bit_index)`), plus bit-field helpers (`sign`, `exponent`, `fraction`).
   - Classification of before/after values: `normal`, `subnormal`, `zero`, `pos_inf`, `neg_inf`, `nan`.
   - Safe hex bitstring (`0xXXXXXXXX`) and tagged JSON-safe value encoding (strictly `allow_nan=False`).
2. **Fault configuration & plan schemas** (`src/bitvigil/faults/models.py`):
   - `FaultModel` ABC (`validate_config`, `generate_fault_plan`, `apply_fault`, `record_fault`, `describe_fault`).
   - `FaultLocation` (`tensor_name`, `flat_index`, optional `multi_index`, `bit_index`).
   - `FaultPlan` (deterministic list of planned faults, seed, model SHA-256 binding, fault type, sampling note, excluded tensors).
   - `FaultEvent` (recorded before/after bit hex, value class, numerical value when finite, delta summary, timestamp, trial ID).
   - Initial fault models:
     - `FP32SingleBitFlip` (deterministic coordinate or seeded random).
     - `FP32TargetedFieldBitFlip` (restrict bit index to `sign`, `exponent`, or `fraction`).
     - `FP32AdditivePerturbation` (explicit magnitude & distribution; separate from bit flips).
3. **Isolated injection engine** (`src/bitvigil/injection/engine.py`):
   - Clones only target tensor(s) or model copy (memory-friendly on `7.67 GiB` RAM).
   - Applies `FaultPlan` exclusively to the disposable copy.
   - Verifies source model SHA-256 before and after injection (`verify_model_unchanged`).
   - Restores/cleans up safely on exception so no partial fault contaminates the baseline.
4. **Single-trial execution & replay** (`src/bitvigil/faults/replay.py`):
   - Execute a single `FaultPlan` against a baseline `ModelAdapter` + `DatasetAdapter`.
   - Compare faulted metrics vs. clean baseline (`D_abs`, `D_rel`, retention, `non_finite_prediction_count`, `non_finite_loss_count`).
   - Replay a saved `FaultPlan` JSON deterministically against the same checksum-verified model.
5. **CLI extension** (minimal):
   - `bitvigil fault inspect-fp32 --value <float> --bit <0..31>` (educational/debug helper).
   - `bitvigil fault run --config <yaml> --output-dir <dir>` (single deterministic trial).

### Explicitly Out of Scope (Deferred)
- Repeated campaigns, stratified sampling, Wilson/bootstrap CIs, layer vulnerability rankings (**Phase 4**).
- INT8 / quantized models (**Phase 5**).
- Activation faults & runtime hooks (**Phase 5**).
- Protection/mitigation strategies (**Phase 6**).
- Mission profiles, Release Gate, PDF Passport, API/Studio (**Phases 7–9**).

---

## 2. Scientific Correctness Rules

1. **Software simulation ≠ hardware fault:** Every `FaultPlan`, `FaultEvent`, and CLI summary labels injections as software-simulated FP32 parameter faults.
2. **Non-uniform bit impact:** Never simplify bit flips to "small error"; exponent flips frequently produce `Inf`, `NaN`, or massive magnitude jumps.
3. **Double-flip involution invariant:** Flipping the same `(tensor, flat_index, bit_index)` twice restores the exact original IEEE 754 bit pattern.
4. **No-fault identity:** An empty `FaultPlan` reproduces clean baseline metrics within floating-point tolerance (`atol=1e-6`).
5. **Model immutability:** Source model SHA-256 verified before and after every trial.
6. **Non-finite honesty:** `NaN`/`Inf` logits and losses are counted and serialized with explicit tags under `allow_nan=False`.

---

## 3. Planned Module Changes

- New: `src/bitvigil/faults/{__init__.py,fp32.py,models.py,replay.py}`
- New: `src/bitvigil/injection/{__init__.py,engine.py}`
- Modified: `src/bitvigil/cli.py` (`fault inspect-fp32`, `fault run`), `src/bitvigil/config/` (`FaultConfig`), docs & `CHANGELOG.md`.
- New tests:
  - `tests/unit/test_fp32.py` (all 32 bit positions on `1.0`, `-0.5`, `0.0`, subnormal, `max_float`, `Inf`/`NaN` transitions, double-flip involution).
  - `tests/scientific/test_fault_toy_models.py` (analytic `y = w*x + b` verification, layer-only mutation check, empty-plan identity, checksum immutability on injected & failed trials, exact replay).
  - `tests/integration/test_fault_mobilenet.py` (fast single-trial deterministic flip on `mobilenet_v3_small` + small subset verifying `FaultEvent` matches actual tensor delta and original weights remain byte-identical).

---

## 4. Risks & Hardware Guardrails

- **RAM (`7.67 GiB`):** Avoid keeping multiple full `mobilenet_v3_small` copies simultaneously; clone only target tensor(s) or copy one disposable model per trial and release immediately.
- **CPU speed:** Keep unit/scientific tests <5 s; real pretrained integration test uses a tiny fixed subset (e.g., 10–30 images).
- **Serialization bugs:** Strict `json.dumps(..., allow_nan=False)` enforced by tests for every `FaultEvent` (including `NaN`/`Inf` flips).
- **Invalid inputs:** Out-of-range `bit_index` (`<0` or `>31`), missing tensor names, non-FP32 target tensors, or flat index overflow fail cleanly **before** cloning or touching any tensor.

---

## 5. Acceptance Criteria (Phase 3 Exit Gate)

1. Hand-calculated IEEE 754 tests verify sign, exponent, fraction, subnormal, zero, `Inf`, and `NaN` bit flips.
2. Double-flip involution restores exact original `hex_bits`.
3. Toy-model forward outputs match analytic calculations after deterministic injection.
4. Empty `FaultPlan` reproduces baseline metrics cleanly.
5. Original model SHA-256 is byte-identical before and after every trial (including error paths).
6. Saved `FaultPlan` replays identically and `FaultEvent` JSON passes strict RFC 8259 parsing.
7. `ruff check`, `ruff format --check`, `mypy`, and `pytest -m "not perf"` all exit `0`.
