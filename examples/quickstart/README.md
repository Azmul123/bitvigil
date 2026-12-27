# BitVigil MVP Quickstart

This folder holds reproducible configurations for BitVigil's CPU-friendly MVP (`v0.1.0`):

- [`imagenette_to_imagenet1k.json`](imagenette_to_imagenet1k.json) — cross-verified mapping from the 10 Imagenette WordNet synsets to ImageNet-1k class indices.
- [`baseline_imagenette2_320.yaml`](baseline_imagenette2_320.yaml) — clean baseline on 300 `imagenette2-320/val` images (`mobilenet_v3_small` `IMAGENET1K_V1`, FP32, CPU).
- [`campaign_mobilenet_sample.yaml`](campaign_mobilenet_sample.yaml) — 12-trial stratified FP32 bit-flip campaign across 4 layers on 100 `imagenette2-320/val` images.

## Run From the Repo Root

```powershell
# 1. Verify environment
.\.venv\Scripts\bitvigil.exe doctor

# 2. Clean baseline (requires Imagenette2-320 extracted at datasets/imagenette2-320/val)
.\.venv\Scripts\bitvigil.exe baseline run `
  --config examples\quickstart\baseline_imagenette2_320.yaml `
  --output-dir .bitvigil\runs\baseline

# 3. Inspect a single FP32 bit flip
.\.venv\Scripts\bitvigil.exe fault inspect-fp32 --value 1.0 --bit 30

# 4. Run the stratified campaign and inspect results
.\.venv\Scripts\bitvigil.exe campaign run `
  --config examples\quickstart\campaign_mobilenet_sample.yaml `
  --output-dir .bitvigil\runs\mvp-sample
.\.venv\Scripts\bitvigil.exe campaign list
.\.venv\Scripts\bitvigil.exe campaign show --run-dir .bitvigil\runs\mvp-sample
```

*Note:* Results reflect **software-simulated FP32 parameter faults** on a finite sample — never physical hardware testing or safety certification. Imagenette2-320's packaging is Apache-2.0, while underlying photos remain subject to ImageNet non-commercial research terms.
