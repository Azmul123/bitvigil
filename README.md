# BitVigil

**Mission-Aware AI Reliability and Adaptive Fault Tolerance**

BitVigil is an open-source, local-first, CPU-friendly AI reliability engineering platform for evaluating how trained neural-network models behave under controlled, software-simulated memory and activation faults, identifying vulnerable components, comparing mitigation strategies, and producing reproducible reliability evidence.

> **Current Status — Release Candidate (`0.1.0.dev0`, Local Verification Complete)**
>
> Phases 1–11 and all approved CPU-safe Phase 12 work packages (`WP-12.1`–`WP-12.6`) are implemented and verified locally: CPU-first core, `bitvigil doctor`, modular CNN and compact synthetic Transformer adapters, verified `MobileNetV3-Small` + `Imagenette2-320` baseline, FP32/INT8/burst/activation fault tooling, multi-trial parameter and activation campaigns, Wilson & bootstrap statistics, Protection Lab benchmarking (including held-out selective top-K protection), Mission Profiles & Release Gate, Reliability Passport (PDF + JSON + SHA-256 manifest with optional `--redact-paths`), regression comparison, benchmark comparability guard, opt-in `importlib.metadata` plugin registry, local FastAPI + SQLite service, React/TypeScript/Vite Studio, stabilized Python SDK (`Experiment`), versioned BitVigil Bench recipes, and GitHub Actions CI/security workflows.
>
> **Deferred (`WP-12.7`):** Large LLMs (7B+), ONNX/TensorFlow adapters, GPU hardware fault-injection bridges (e.g., NVBitFI), and hosted public benchmark portal.

## What BitVigil Is (and Is Not)

- **Implemented scope:** Controlled **software-simulated** fault injection (FP32 parameter bit flips, metadata-validated INT8/UINT8 parameter bit flips, consecutive burst flips, and temporary forward-hook activation faults) on PyTorch `MobileNetV3-Small` and compact synthetic `nn.TransformerEncoder` models; reproducible seeded campaigns and deterministic replay; layer/component-group vulnerability analysis; mitigation overhead comparison with held-out validation; mission-aware `PASS` / `FAIL` / `INSUFFICIENT_EVIDENCE` gating; traceable Reliability Passports; local-only API & Studio; and opt-in plugin discovery.
- **Not in scope (never claimed):** Physical hardware/DRAM/SRAM/radiation fault injection, formal safety certification (medical, aerospace, automotive, industrial), exhaustive reliability proof or zero-failure guarantees from finite samples, production-validated hardening, or uploading private models/datasets.

## Local Installation (Windows PowerShell, CPU-Only)

BitVigil uses a dedicated virtual environment and **CPU-only PyTorch wheels** so it runs cleanly on laptops without a CUDA GPU:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional runtime extras: `bitvigil[passport]` (ReportLab PDF export) and `bitvigil[api]` (FastAPI, SQLAlchemy, Uvicorn).

## Quick Commands

See [examples/quickstart/README.md](examples/quickstart/README.md) for the runnable walkthrough:

```powershell
.\.venv\Scripts\bitvigil.exe --version
.\.venv\Scripts\bitvigil.exe doctor
.\.venv\Scripts\bitvigil.exe model inspect --spec-only
.\.venv\Scripts\bitvigil.exe baseline run --config examples\quickstart\baseline_imagenette2_320.yaml --output-dir .bitvigil\runs\baseline
.\.venv\Scripts\bitvigil.exe fault inspect-fp32 --value 1.0 --bit 30
.\.venv\Scripts\bitvigil.exe fault inspect-int8 --raw-int 1 --bit 7 --dtype int8 --scale 0.1 --zero-point 0
.\.venv\Scripts\bitvigil.exe campaign run --config examples\quickstart\campaign_mobilenet_sample.yaml --output-dir .bitvigil\runs\mvp-sample
.\.venv\Scripts\bitvigil.exe campaign list
.\.venv\Scripts\bitvigil.exe campaign show --run-dir .bitvigil\runs\mvp-sample
.\.venv\Scripts\bitvigil.exe campaign compare --baseline-run .bitvigil\runs\run_a --candidate-run .bitvigil\runs\run_b
.\.venv\Scripts\bitvigil.exe benchmark list
.\.venv\Scripts\bitvigil.exe benchmark validate-pair --run-a .bitvigil\runs\run_a --run-b .bitvigil\runs\run_b
.\.venv\Scripts\bitvigil.exe report export --run-dir .bitvigil\runs\mvp-sample --output-dir .bitvigil\passports\sample --redact-paths
.\.venv\Scripts\bitvigil.exe plugin list
.\.venv\Scripts\bitvigil.exe api serve
```

## Development Checks

```powershell
.\.venv\Scripts\ruff.exe check src tests examples\quickstart\sdk_demo.py
.\.venv\Scripts\ruff.exe format --check src tests examples\quickstart\sdk_demo.py
.\.venv\Scripts\mypy.exe src/bitvigil
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\pytest.exe -m perf
```

## Documentation

- [Architecture](docs/architecture.md)
- [Technical Decisions (ADRs)](docs/technical-decisions.md)
- [Risk Register](docs/risk-register.md)
- [Roadmap](docs/roadmap.md)
- [Testing Strategy](docs/testing-strategy.md)
- [Plugin Developer Guide](docs/plugins.md)
- [Scientific Remediation Batch A](docs/scientific-remediation-batch-a-report.md)
- [Engineering Remediation Batch B](docs/engineering-remediation-batch-b-report.md)
- [Remediation Batch C](docs/remediation-batch-c-report.md)
- [Dependency Security Remediation](docs/dependency-security-remediation-report.md)

## License & Attribution

Copyright 2026 Syed Azmul Haque. Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
Citation metadata is provided in [CITATION.cff](CITATION.cff).

## Security, Privacy & Known Limitations

- **Local-first & zero telemetry:** No automatic uploads of models, datasets, or reports.
- **Safe loading & manifest integrity:** Prefers `.safetensors`; enforces `torch.load(..., weights_only=True)` and configurable file-size caps (`1 MiB` YAML, `2 GiB` weights); verifies `manifest.sha256` before reading saved run directories.
- **Path redaction (`--redact-paths`):** By default, manifests and exported Passports may record local dataset paths and `python_executable` for provenance. Pass `--redact-paths` to `bitvigil report export` (or `redact_paths=True` in the SDK) before sharing Passports externally.
- **API loopback-only default:** `bitvigil api serve` binds to `127.0.0.1` by default with **no authentication, TLS, or rate limiting** and emits a stderr warning on non-loopback hosts. Do not expose the API directly to untrusted networks.
- **Opt-in plugin trust boundary:** `bitvigil plugin list` inspects metadata only and never executes plugin code. Explicitly allow-listed Python plugins execute in-process with caller OS privileges.
- **Open dependency advisory & audit limitations:** `pip-audit` currently reports **1 unpatched upstream transitive advisory**: `pillow 13.0.0` (`CVE-2026-137940` in `PIL.ImageMath`; no fix available on PyPI yet; `0` `ImageMath` references found in `src/bitvigil/`, `tests/`, `torchvision`, or `reportlab`). Additionally, local-tag `torch 2.16.0+cpu` and `torchvision 0.29.2+cpu` wheels are skipped by `pip-audit`'s PyPI index check (see [SECURITY.md](SECURITY.md) for separate advisory verification). **Zero vulnerabilities is not claimed.**
- **Reporting vulnerabilities:** See [SECURITY.md](SECURITY.md) (`syedazmul786@gmail.com`).
