# Contributing to BitVigil

Contributions are welcome under the **Apache License 2.0** (see [LICENSE](LICENSE)).

## Standards

1. **Scientific honesty:** Distinguish software-simulated faults from physical hardware faults; never fabricate results or claim safety certification.
2. **Isolation & safety:** Never mutate original models; verify canonical SHA-256 checksums; use `yaml.safe_load` and strict RFC 8259 JSON (`allow_nan=False`).
3. **Minimal, tested changes:** Add unit or scientific validation tests for any behavior affecting calculations, fault semantics, or security boundaries.
4. **No secrets or private data:** Do not commit credentials, tokens, private weights, local paths, or unlicensed datasets.

## Local Checks

Run before opening a pull request:

```powershell
.\.venv\Scripts\ruff.exe check src tests examples\quickstart\sdk_demo.py
.\.venv\Scripts\ruff.exe format --check src tests examples\quickstart\sdk_demo.py
.\.venv\Scripts\mypy.exe src/bitvigil
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\pytest.exe -m perf
```

## License

Copyright 2026 Syed Azmul Haque. By submitting a contribution to BitVigil, you agree that your contribution is licensed under the Apache License 2.0 (see [LICENSE](LICENSE) §5).
