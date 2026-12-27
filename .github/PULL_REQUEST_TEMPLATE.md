## Summary
<!-- Briefly describe what changed and why. -->

## Scientific & Security Checklist
- [ ] Software-simulated faults are clearly distinguished from physical hardware faults.
- [ ] Original model weights remain unchanged (SHA-256 verified where applicable).
- [ ] Non-finite values (`NaN`/`Inf`) are handled explicitly without crashing or silent omission.
- [ ] No fabricated benchmark results, screenshots, or safety-certification claims.
- [ ] No secrets, tokens, private datasets, or unlicensed model weights added.
- [ ] Tests added/updated for any behavior or calculation change.

## Verification Run
- [ ] `ruff check src tests examples/quickstart/sdk_demo.py`
- [ ] `ruff format --check src tests examples/quickstart/sdk_demo.py`
- [ ] `mypy src/bitvigil`
- [ ] `pytest -m "not perf"`
- [ ] `cd apps/studio && npm run build` (if Studio or API changed)
