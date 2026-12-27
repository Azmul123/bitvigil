# BitVigil — Phase 12 Compatibility & License Matrix

> Verified against the actual workspace and upstream repository/package metadata as of 26 December 2026.

---

## 1. Host & Runtime Compatibility

| Environment | Status | Notes |
| :--- | :--- | :--- |
| **Windows 11 Pro (`64-bit`), Python `3.12.10`, CPU-only (`i5-1135G7`, `7.67 GiB` RAM, Intel Iris Xe)** | **Verified** | All 67 tests pass; `mobilenet_v3_small` + `imagenette2-320` baseline & 12-trial campaign verified |
| **Linux (Ubuntu), Python `3.11` / `3.12`, CPU-only** | **Configured in CI (unexecuted)** | Defined in `.github/workflows/ci.yml`; runs once GitHub remote is created |
| **Node.js `24.20` (`apps/studio`)** | **Verified** | `npm.cmd run build` (`tsc --noEmit && vite build`) passes in `1.61s` |
| **NVIDIA CUDA GPU / NVBitFI** | **Unavailable on host** | No CUDA GPU present; future Linux+NVIDIA optional bridge only |
| **Large LLMs (7B+ params)** | **Infeasible on host** | Exceeds `7.67 GiB` physical RAM even in INT4/FP16 |

---

## 2. Installed Core & Optional Dependency Matrix

| Package | Installed Version | License | Compatibility w/ Apache-2.0 | Group |
| :--- | :--- | :--- | :---: | :--- |
| `torch` | `2.16.0+cpu` | BSD-3-Clause | Compatible | Core |
| `torchvision` | `0.29.2+cpu` | BSD-3-Clause | Compatible | Core |
| `numpy` | `2.5.5` | BSD-3-Clause | Compatible | Core |
| `scipy` | `1.18.1` | BSD-3-Clause | Compatible | Core |
| `pydantic` | `2.14.4` | MIT | Compatible | Core |
| `PyYAML` | `6.0.5` | MIT | Compatible | Core |
| `safetensors` | `0.8.0` | Apache-2.0 | Compatible | Core |
| `reportlab` | `4.5.1` | BSD (modified) | Compatible | Optional (`passport`) |
| `fastapi` | `0.168.5` | MIT | Compatible | Optional (`api`) |
| `sqlalchemy` | `2.1.10` | MIT | Compatible | Optional (`api`) |
| `uvicorn` | `0.58.0` | BSD-3-Clause | Compatible | Optional (`api`) |
| `pytest` / `ruff` / `mypy` / `httpx` | `9.2.0` / `0.17.8` / `1.20.2` / `0.29.0` | MIT / Apache-2.0 / MIT / BSD-3-Clause | Compatible | Dev |

---

## 3. Candidate Phase 12 Optional Dependencies (Not Yet Installed)

| Package / Project | License | Purpose | Install Status |
| :--- | :--- | :--- | :--- |
| `onnx` | Apache-2.0 | Cross-framework declarative IR | Deferred (WP-12.7) |
| `onnxruntime` | MIT | CPU/edge inference runtime | Deferred (WP-12.7) |
| `transformers` | Apache-2.0 | Small pretrained Transformer loading | Deferred (WP-12.5 optional; synthetic first) |
| `httpx2` | Check upstream before adding | Address Starlette `TestClient` deprecation warning | Optional cleanup |
| `NVBitFI` | Apache-2.0 | GPU register-level FI (Linux + NVIDIA only) | External / out of host scope |
