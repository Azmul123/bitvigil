# BitVigil — Testing & Scientific Validation Strategy

> **Principle:** A feature is **not** done because code was generated. Every scientific calculation, fault operation, statistical estimator, and invariant must be backed by automated, reproducible tests.

---

## 1. Test Pyramid

| Layer | Directory | Target Speed | Purpose |
| :--- | :--- | :--- | :--- |
| **Unit tests** | `tests/unit/` | Milliseconds | IEEE 754 bit math, config validation, RNG seeding, metrics formulas, Wilson/bootstrap CIs, safe YAML/JSON serialization, CLI parsing. |
| **Scientific validation** | `tests/scientific/` | Seconds | Hand-calculated deterministic toy models verifying exact fault impact, NaN/Inf propagation, no-fault identity, replay determinism, and statistical calibration. |
| **Integration tests** | `tests/integration/` | Seconds–minute (CPU) | End-to-end flows: load model -> baseline -> fault plan -> isolated injection -> campaign -> summary -> JSON/CSV export -> checksum check. |
| **Performance tests** | `tests/performance/` | Opt-in (`-m perf`) | Overhead tracking for cloning, fault-plan generation, evaluation, stats, and reporting on the 4-core CPU / 8 GB RAM baseline. |
| **API/UI E2E** *(Phase 9+)* | `tests/e2e/` | Minutes | FastAPI contract parity with Core, subprocess cancellation, upload validation, React Studio critical journeys. |

---

## 2. Mandatory Scientific Invariants

Every relevant phase must enforce these automated assertions:

1. **Original model immutability:** SHA-256 of the source model's state dictionary and parameter tensors is **byte-identical** before and after every baseline run, faulted trial, failed trial, and cancelled campaign.
2. **No-fault identity:** Running a campaign with 0 injected faults reproduces baseline metrics, predictions, and confusion matrix within declared floating-point tolerance (`atol=1e-6` on deterministic CPU execution).
3. **Exact bit-flip verification:** Given a known FP32 value (e.g., `1.0`, `-0.5`, subnormal, `0.0`) and bit index `b ∈ [0, 31]`:
   - XOR flips **only** bit `b`.
   - Sign flip (`b=31`) negates value (`1.0 -> -1.0`).
   - Exponent flips (`b ∈ [23, 30]`) match hand-computed IEEE 754 results, including transitions to `Inf`, `NaN`, `subnormal`, or `zero`.
   - Fraction flips (`b ∈ [0, 22]`) match exact mantissa delta.
   - Double-flipping the same `(tensor, index, bit)` restores the original exact bit pattern (`hex_bits_after == hex_bits_before`).
4. **Fault-plan fidelity & replay:** Every injected coordinate, bit index, before-value, and after-value in `FaultEvent` matches the actual delta applied to the cloned tensor. Re-running with the same `config.json` + seed yields the exact same `FaultPlan`.
5. **Non-finite transparency:** Models containing `NaN`/`Inf` outputs or weights never silently disappear from metrics or crash JSON export (`allow_nan=False`). `non_finite_count` accurately matches raw counts.
6. **Summary-to-raw consistency:** Every mean, median, SD, quantile, failure rate, and confidence interval in `summary.json` (and later PDF Passport) matches recomputation directly from `trials.csv`.
7. **Zero-failure honesty:** When `0` failures occur in `N` trials, the output records `"0 failures observed in N trials"` plus the upper Wilson bound (never `0.0` failure probability without uncertainty).
8. **Fail-fast validation:** Invalid configs (out-of-range bit index `32`, unknown layer name, negative trial count, unsupported dtype/quantization scheme, unknown YAML fields) raise actionable validation errors **before** any model is loaded or mutated.
9. **Cancellation & error safety:** Interrupting a campaign leaves the run directory marked `incomplete`/`cancelled` with intact partial rows and an untouched original model.
10. **Direction-aware metrics:** Tests verify `D_abs`, `D_rel`, retention, and recovery fraction handle `higher_is_better`, `lower_is_better`, `B == 0`, `B == U`, negative recovery, and recovery `> 1.0`.

---

## 3. Toy-Model Scientific Validation Fixtures

To avoid relying solely on noisy real datasets or slow downloads, `tests/scientific/` will use tiny deterministic models:

- **1-layer linear / scalar toy net** (`y = w*x + b`): Exact expected output after flipping sign, exponent, or fraction bit of `w` or `b` computed analytically in the test.
- **2-layer tiny MLP / ConvNet** (fixed synthetic weights, fixed deterministic input tensor, no randomness):
  - Verify layer-restricted campaign only touches target layer tensors.
  - Verify uniform/stratified sampling ratios match declared probabilities over large `N` (chi-square / tolerance check).
  - Verify paired baseline vs. faulted evaluation uses the exact same input ordering.
- **Zero-failure / all-failure / mixed-failure synthetic trial tables:** Verify Wilson CI bounds match known analytical values (and `scipy.stats` cross-checks where applicable).

---

## 4. Static Analysis, Security & Quality Gates

Configured in `pyproject.toml` and `.github/workflows/ci.yml` (starting Phase 1):

- **Lint & Format:** `ruff check` and `ruff format --check`.
- **Type Checking:** `mypy` on `src/bitvigil/` (strictness increased as core stabilizes).
- **Tests:** `pytest -m "not perf"` across supported Python versions (initially `3.11` and `3.12` on Linux CI, plus Windows check matching the host OS).
- **Safe parsing & deserialization checks:** Tests verifying `yaml.safe_load` rejects unsafe Python object tags (`!!python/object`), path-traversal inputs are rejected, and JSON output passes strict RFC 8259 parsing (`json.loads(..., parse_constant=reject)`).
- **Security review:** CodeRabbit PR/diff checks and dependency license/vulnerability audit prior to tagged releases.

---

## 5. Benchmark & Reporting Integrity

- Separate **quick test fixtures** (synthetic) from **real benchmark results** (documented dataset, split, preprocessing, hardware, software versions, seeds).
- Never commit fabricated metrics, screenshots, or placeholder results presented as real experiments.
- Document every known limitation alongside test results (CPU-only timing variance, nondeterministic floating-point ops across hardware/BLAS, software simulation vs. physical hardware faults).

---

## 6. Definition of Done (Per Phase)

1. All phase acceptance criteria verified with evidence.
2. Unit, scientific, and integration tests added and passing.
3. `ruff` and `mypy` pass with zero errors.
4. Diff inspected carefully (no stray files, secrets, or unintended mutations).
5. Docs updated to reflect **implemented** reality vs. planned roadmap.
6. Manual quickstart / CLI command exercised on real output.
7. Limitations explicitly documented and phase approved by the user before advancing.
