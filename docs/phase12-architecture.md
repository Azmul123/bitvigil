# BitVigil — Phase 12 Architecture Extensions

> **Status:** Proposed design extension (Phase 12 planning only). Existing Phases 1–11 modules remain unchanged and backward compatible.

---

## 1. Extension Overview

```mermaid
flowchart TD
    subgraph Existing["Existing Core (Phases 1-11, Unchanged)"]
        ADP["adapters/ (CNN + Datasets)"]
        FLT["faults/ (FP32, INT8, Burst, Activation)"]
        CMP["campaigns/ (Seeded Runner)"]
        MIT["mitigation/ (4 Strategies)"]
        GATE["mission/ & gates/"]
        RPT["reports/ (Passport PDF/JSON)"]
        BENCH["bench/ (Recipes)"]
        API["api/ & apps/studio/"]
    end

    subgraph P12["Proposed Phase 12 Extensions"]
        REG["analysis/compare.py — WP-12.1 Regression Engine"]
        PLG["plugins/registry.py — WP-12.2 Opt-In Registry"]
        BVAL["bench/compare.py — WP-12.4 Comparability Guard"]
        TRF["adapters/transformer.py — WP-12.5 Compact Transformer"]
        SEL["mitigation/selective.py — WP-12.6 Held-Out Selective Protection"]
    end

    CMP --> REG
    REG --> BVAL
    BENCH --> BVAL
    PLG -. "explicit allow-list only" .-> ADP
    PLG -. "explicit allow-list only" .-> FLT
    PLG -. "explicit allow-list only" .-> MIT
    TRF --> CMP
    SEL --> MIT
    GATE --> RPT
    MIT --> RPT
    REG --> RPT
```

---

## 2. Module Contracts

### 2.1 Reliability Regression Engine (`WP-12.1` — `src/bitvigil/analysis/compare.py`)
- Input: two saved run directories (or `CampaignResult` pairs).
- Steps:
  1. Verify comparability invariants (`dataset_sha256`, `preprocessing`, `strategy`, `values_per_trial`, `bits_per_value`, `bit_field`, `degradation_threshold`).
  2. Emit structured `ComparabilityCheck` list (`MATCH`, `DIFF`, `MISSING`).
  3. Compute directional deltas (baseline acc, mean degradation, failure rate, Wilson upper bound, non-finite trial count, wall-time ratio).
  4. Classify verdict: `IMPROVED`, `UNCHANGED`, `REGRESSED`, or `INCOMPARABLE`.
- Never silently compares incompatible runs.

### 2.2 Opt-In Plugin Registry (`WP-12.2` — `src/bitvigil/plugins/`)
- Uses stdlib `importlib.metadata.entry_points` across declared groups:
  - `bitvigil.fault_models`
  - `bitvigil.model_adapters`
  - `bitvigil.dataset_adapters`
  - `bitvigil.metrics`
  - `bitvigil.mitigations`
  - `bitvigil.exporters`
- **Security rules (mandatory):**
  - **Discovery != execution:** `list_plugins()` inspects entry-point metadata only; `ep.load()` runs **only** for plugin names present in an explicit user allow-list (`enabled_plugins`).
  - Each plugin must declare a `PluginManifest` (`name`, `version`, `api_version`, `kind`, `required_dependencies`, `trust_note`).
  - Major `api_version` mismatch fails loudly with `PluginCompatibilityError`.
  - No automatic network downloads or shell execution.

### 2.3 Compact Transformer Adapter (`WP-12.5` — `src/bitvigil/adapters/transformer.py`)
- Subclasses `ModelAdapter` cleanly without changing CNN callers.
- Classifies parameter tensors into semantic groups via deterministic name rules:
  - `embedding`, `attention_qkv`, `attention_out`, `ffn`, `norm`, `head`, `other`.
- Starts with a **deterministic synthetic `nn.TransformerEncoder` classifier** (zero download, <50K params, CPU-only) so attention/FFN/embedding vulnerability comparisons run in <2 s.
- Optional Hugging Face `transformers` support is kept behind a separate optional extra (`[project.optional-dependencies] transformers`) and **not** installed until explicitly approved.

### 2.4 Held-Out Selective Protection (`WP-12.6`)
- Two-phase protocol to prevent overfitting:
  1. **Discovery campaign** (seed `S1`) ranks candidate FP32 tensors.
  2. **Held-out validation campaign** (seed `S2 != S1`) evaluates selective checkpointing/protection strictly on top-K tensors vs. unprotected vs. full-model backup, measuring exact `extra_memory_bytes` savings and retained recovery fraction.
- Activation campaigns remain tagged `software_simulated_activation_fault`, strictly separate from parameter faults.

### 2.5 Security, Privacy & Performance Boundaries
- **Zero default telemetry** across all Phase 12 extensions.
- **No raw weights in SQLite, JSON reports, or PDF Passports.**
- **CPU-first RAM budget:** Single active model clone per trial; keep local experiments ≤ `~1–2 GiB` peak RSS on this `7.67 GiB` host.
- **Safe loading:** `safetensors` and `torch.load(..., weights_only=True)` remain mandatory defaults.
