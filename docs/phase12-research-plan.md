# BitVigil — Phase 12 Research & Prioritized Implementation Plan

> **Status:** Audit & planning specification complete (26 December 2026). **No Phase 12 feature code has been implemented yet — awaiting approval.**

---

## 1. Research Review (Verified Prior Work vs. BitVigil Positioning)

Before designing Phase 12, relevant open-source tools and research areas were reviewed:

| Project / Area | Verified Scope | Verified License | Relevance to Phase 12 |
| :--- | :--- | :--- | :--- |
| **LLMFI** (`hyfshishen/LLMFI`) | PyTorch + Hugging Face runtime fault injection for autoregressive LLMs (weights, activations via hooks, experimental KV cache; prefill vs. decode phases) | Apache-2.0 | Reference for Transformer/attention fault targeting & structured phase logging |
| **PyTorchFI** (`pytorchfi/pytorchfi`) | Runtime weight/neuron perturbation for PyTorch DNNs | NCSA | Foundational runtime FI model |
| **MRFI** (`fffasttime/MRFI`, arXiv:2306.11758) | Configurable multi-resolution PyTorch fault injection | MIT | Reference for multi-resolution analysis |
| **GoldenEye** (`ma3mool/goldeneye`) | Functional numeric-format simulator & fault injection in PyTorch | MIT | Reference for precision/quantization studies |
| **ONNX** (`onnx/onnx`) & **ONNX Runtime** (`microsoft/onnxruntime`) | Declarative model IR & CPU/edge inference runtime | Apache-2.0 / MIT | Future cross-framework adapter target (paired with `safetensors`, Apache-2.0) |
| **NVBitFI** (`NVlabs/nvbitfi`) | GPU SASS register-level dynamic binary instrumentation | Apache-2.0 | Separate future bridge (requires Linux + NVIDIA GPU — incompatible with host) |

**Positioning (honest scope):** BitVigil does **not** claim to have invented Transformer bit-flip injection, selective protection, or plugin entry points. Its contribution is unifying **reproducible regression comparison, explicit opt-in plugins, strict comparability checks for benchmarks, held-out selective protection validation, and traceable Reliability Passports** in a single CPU-first, zero-telemetry platform.

---

## 2. Prioritization Criteria

Work packages are ranked by:
1. **Scientific value** (closes real evidence/reproducibility gaps).
2. **Developer usefulness** (high leverage on existing Phases 1–11).
3. **Feasibility on ordinary hardware** (`4C/8T` CPU, `7.67 GiB` RAM, no CUDA GPU).
4. **Maintainability & zero bloat** (minimal new dependencies).
5. **Backward compatibility** (preserves all existing CLI/API/SDK contracts).

---

## 3. Prioritized Work Packages (Independently Testable)

### WP-12.1 — Model-Version Reliability Regression & Historical Comparison *(Priority 1 — Highest Value)*
- **Objective:** Compare two completed campaign runs (`v1` vs. `v2`) or two model versions under strictly verified matching dataset/preprocessing/fault configs; flag regressions in baseline accuracy, mean degradation, failure rate, Wilson upper bound, and non-finite trial counts.
- **Dependencies:** Existing `campaigns/`, `statistics/`, `gates/` (zero new deps).
- **Hardware cost:** Negligible (JSON/CSV comparison, <1 s on CPU).
- **Acceptance criteria:** Refuses incomparable comparisons unless explicitly marked exploratory; unit tests verify regression/improvement/incomparable verdicts; CLI `bitvigil campaign compare --baseline-run <A> --candidate-run <B>`.

### WP-12.2 — Explicit Opt-In Plugin Architecture *(Priority 2 — High Ecosystem Leverage)*
- **Objective:** Add `src/bitvigil/plugins/` supporting explicit opt-in discovery via Python `importlib.metadata` entry points (`bitvigil.fault_models`, `bitvigil.model_adapters`, `bitvigil.dataset_adapters`, `bitvigil.metrics`, `bitvigil.mitigations`, `bitvigil.exporters`) with API-version declarations, dependency declarations, and **no automatic execution of untrusted plugins**.
- **Dependencies:** Standard library only (zero new deps).
- **Hardware cost:** Negligible.
- **Acceptance criteria:** Incompatible API version rejected loudly; untrusted plugins stay disabled unless explicitly allow-listed; working local example plugin tested.

### WP-12.3 — Enhanced Reliability Passport & Artifact Hydration *(Priority 3)*
- **Objective:** Fix the Phase 8 gap where `build_passport_from_run_dir()` leaves `mitigation_comparisons`, `mission_profile`, and `release_gate` empty; support optional `--mission-profile` and `--mitigation-report` inputs in `bitvigil report export`; include compact per-trial summary table in PDF and Passport schema version validation.
- **Dependencies:** Existing `reports/`, `gates/`, `mitigation/`, `reportlab`.
- **Hardware cost:** Negligible (<1 s per PDF).
- **Acceptance criteria:** Exported PDF & JSON carry real Mission Profile + Release Gate + Mitigation overhead when supplied; SHA-256 manifest verifies every output; strict RFC 8259 JSON.

### WP-12.4 — Public Benchmark Validation & Comparability Guard *(Priority 4)*
- **Objective:** Add a benchmark result validator (`bitvigil benchmark validate-pair`) enforcing shared model/dataset/preprocessing/fault-budget/software metadata before comparing two runs side by side; document contribution rules for external benchmark submissions.
- **Dependencies:** WP-12.1, existing `bench/`.
- **Hardware cost:** Negligible.
- **Acceptance criteria:** Rejects mismatched dataset SHA-256, fault budget, or bit-field comparisons; outputs structured diff explaining every mismatch.

### WP-12.5 — Compact Transformer Reliability Adapter *(Priority 5 — Research)*
- **Objective:** Implement a modular `PyTorchTransformerAdapter` targeting **small CPU-friendly Transformers** — starting with a **deterministic synthetic `nn.TransformerEncoder` fixture** (`d_model=32, 2 layers`, <50K params, zero downloads) classifying tensors by semantic group (`embedding`, `attention_qkv`, `attention_out`, `ffn`, `norm`, `head`). Optionally validate on a tiny public pretrained model only after size/license approval.
- **Dependencies:** Existing PyTorch CPU (zero new deps for synthetic fixture; optional `transformers` extra deferred until approved).
- **Hardware cost:** Low (<200 MB RAM for synthetic & tiny models).
- **Acceptance criteria:** Group-level vulnerability analysis distinguishes attention vs. FFN vs. embedding; original model SHA-256 unchanged; non-finite propagation handled cleanly.

### WP-12.6 — Advanced Mitigation & Activation Campaign Research *(Priority 6 — Research)*
- **Objective:** Wire existing `run_with_activation_faults` into a bounded activation-campaign runner (separate `software_simulated_activation_fault` stream), add **selective parameter protection** (protect top-K layers identified on a *discovery* seed, then evaluate on a *held-out* validation seed to prevent overfitting!), and add numerical activation range-monitoring hooks.
- **Dependencies:** Existing `faults/activation.py`, `mitigation/`, `campaigns/`.
- **Hardware cost:** Low–Medium (CPU-bounded small subsets).
- **Acceptance criteria:** Held-out validation explicitly separated from discovery; memory/latency overhead reported honestly; never claims guaranteed protection.

### WP-12.7 — Deferred / Hardware-Constrained Future Work *(Out of Scope on This Host)*
- **Large LLMs (7B+ params, KV-cache fault injection):** Exceeds `7.67 GiB` RAM on this CPU laptop.
- **ONNX Runtime / TensorFlow cross-framework adapters:** Requires optional `onnx`/`onnxruntime` installs (defer until core WP-12.1–12.6 stabilize).
- **NVBitFI GPU SASS register-level bridge:** Requires Linux + NVIDIA GPU + CUDA (impossible on Intel Iris Xe Windows host).
- **Hosted public benchmark portal:** Separate web infrastructure & moderation governance; defer until public GitHub release gains external contributors.

---

## 4. Recommended Execution Sequence

1. **Batch A (Immediate value, zero new deps):** `WP-12.1` (Regression Compare) → `WP-12.3` (Passport Hydration) → `WP-12.4` (Benchmark Comparability Guard).
2. **Batch B (Extensibility, zero new deps):** `WP-12.2` (Opt-in Plugin Architecture).
3. **Batch C (Research expansion, CPU-safe):** `WP-12.5` (Compact Transformer Adapter, synthetic first) → `WP-12.6` (Held-out Selective Protection + Activation Campaigns).
4. **Deferred:** `WP-12.7` (hardware-gated / large external deps).

---

## 5. Known Technical Cleanup Tracked Alongside Phase 12
- Fix stale intro phrasing in `README.md:5` ("planned open-source" → "open-source").
- Note `CHANGELOG.md:91` as historical Phase 1 context.
- Monitor Starlette `httpx` → `httpx2` deprecation warning in `test_api.py`.
