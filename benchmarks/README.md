# BitVigil Bench

Versioned, reproducible benchmark recipes (`benchmarks/recipes/*.yaml`).

## Comparability Rules
- Only compare results sharing the same `model_sha256`, `dataset_sha256`, preprocessing, fault model, and BitVigil/PyTorch versions.
- Never combine incomparable runs into a single misleading leaderboard.
- Label sampled recipes explicitly; do not imply untested parameters are safe.

## Commands
```powershell
.\.venv\Scripts\bitvigil.exe benchmark list
.\.venv\Scripts\bitvigil.exe benchmark run --recipe synthetic-smoke-v1 --output-dir .bitvigil\runs\bench-smoke
```
