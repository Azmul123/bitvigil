"""Regression tests for Scientific Remediation Batch A (F-SCI-01 through F-SCI-10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from torch.utils.data import DataLoader, TensorDataset

from bitvigil.adapters import (
    CompactTransformerConfig,
    ImageFolderSynsetDatasetAdapter,
    PyTorchCNNAdapter,
    PyTorchTransformerAdapter,
    make_synthetic_token_dataloader,
)
from bitvigil.analysis import compare_campaign_runs
from bitvigil.campaigns import ActivationCampaignConfig, run_activation_campaign
from bitvigil.config import BaselineConfig, CampaignConfig
from bitvigil.faults import (
    ActivationFaultConfig,
    DeterministicBitFlipFaultModel,
    INT8QuantizationSpec,
    PlannedFault,
    apply_bit_flips_uint32,
    dequantize_int8_tensor,
    float32_to_uint32,
    inspect_int8_bit_flip,
    replay_fault_plan,
    run_with_activation_faults,
)
from bitvigil.injection import get_eligible_fp32_parameters
from bitvigil.reports import build_passport_from_run_dir
from bitvigil.statistics import summarize_campaign_trials


def _make_run_dir(
    run_dir: Path,
    *,
    campaign_id: str,
    target_tensors: list[str] | None,
    fault_mechanism: str = "software_simulated_parameter_fault",
    fail_rate: float = 0.0,
    ci_lower: float = 0.0,
    ci_upper: float = 0.24,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payloads: dict[str, Any] = {
        "config.json": {
            "strategy": "stratified_by_layer",
            "values_per_trial": 1,
            "bits_per_value": 1,
            "bit_field": "any",
            "target_tensors": target_tensors,
            "degradation_threshold": 0.05,
            "confidence_level": 0.95,
            "seed": 42,
        },
        "environment.json": {
            "bitvigil_version": "0.1.0.dev0",
            "os_name": "Windows",
            "machine": "AMD64",
        },
        "model_manifest.json": {
            "model_id": "mobilenet_v3_small",
            "architecture": "MobileNetV3",
            "framework": "pytorch",
            "weights_source": "none",
            "weights_id": None,
            "num_classes": 1000,
            "total_parameters": 10,
            "dtypes": ["torch.float32"],
            "total_bytes": 40,
            "model_sha256": "a" * 64,
        },
        "dataset_manifest.json": {
            "dataset_id": "ds",
            "name": "ds",
            "source": "synthetic",
            "split": "val",
            "sample_count": 10,
            "num_classes_in_subset": 2,
            "class_mapping": {},
            "preprocessing": {"crop_size": 224},
            "dataset_sha256": "b" * 64,
            "seed": 42,
            "license_notes": "test",
        },
        "baseline.json": {
            "accuracy": 0.8,
            "top5_accuracy": None,
            "mean_cross_entropy_loss": 0.5,
            "wall_time_sec": 0.1,
            "mean_latency_ms_per_sample": 1.0,
            "throughput_samples_per_sec": 100.0,
            "device": "cpu",
        },
        "summary.json": {
            "campaign_id": campaign_id,
            "status": "completed",
            "fault_mechanism": fault_mechanism,
            "original_model_unchanged": True,
            "summary": {
                "total_trials_planned": 12,
                "completed_trials": 12,
                "failed_trials": 0,
                "cancelled_trials": 0,
                "sampling_label": "sampled",
                "accuracy_delta_stats": {"mean": 0.01, "median": 0.0, "max": 0.05},
                "failure_rate": {
                    "proportion": fail_rate,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "note": "test",
                },
                "non_finite_trial_count": 0,
                "layer_summaries": [],
                "warnings": [],
            },
        },
    }
    import hashlib

    hash_lines: list[str] = []
    for name, data in payloads.items():
        raw = json.dumps(data).encode("utf-8")
        (run_dir / name).write_bytes(raw)
        hash_lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
    csv_raw = b"trial_id,num_fault_events,wall_time_sec\nt0,1,0.01\n"
    (run_dir / "trials.csv").write_bytes(csv_raw)
    hash_lines.append(f"{hashlib.sha256(csv_raw).hexdigest()}  trials.csv")
    (run_dir / "manifest.sha256").write_bytes(("\n".join(hash_lines) + "\n").encode("utf-8"))
    return run_dir


@pytest.mark.scientific
def test_fsci01_target_tensors_mismatch_is_incomparable(tmp_path: Path) -> None:
    run_a = _make_run_dir(tmp_path / "a", campaign_id="a", target_tensors=["features.0.0.weight"])
    run_b = _make_run_dir(tmp_path / "b", campaign_id="b", target_tensors=["classifier.3.weight"])
    rep = compare_campaign_runs(run_a, run_b)
    assert rep.comparable is False
    assert rep.verdict == "INCOMPARABLE"
    assert any("target_tensors" in r for r in rep.reasons)


@pytest.mark.scientific
def test_fsci02_and_fsci07_activation_sign_and_warnings() -> None:
    cfg = CompactTransformerConfig(
        vocab_size=16,
        seq_len=4,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        num_classes=3,
        seed=42,
    )
    model = PyTorchTransformerAdapter(cfg).load_model()
    loader = make_synthetic_token_dataloader(
        num_samples=16, seq_len=4, vocab_size=16, num_classes=3, batch_size=8, seed=1
    )
    res = run_activation_campaign(
        model,
        loader,
        ActivationCampaignConfig(
            campaign_id="sign-test",
            seed=7,
            num_trials=2,
            target_modules=["head"],
            bit_field="exponent",
            only_call_index=0,
            batch_size=8,
        ),
    )
    for t in res.trials:
        assert t.accuracy_delta_abs == pytest.approx(t.baseline_accuracy - t.faulted_accuracy)
    assert any("Single-batch activation scope" in w for w in res.summary.warnings)
    assert any("untested activation elements" in w for w in res.summary.warnings)

    summary = summarize_campaign_trials(
        total_trials_planned=2,
        completed_deltas=[0.1, 0.2],
        completed_failures=[True, True],
        completed_non_finite_flags=[False, False],
        per_tensor_records=[("a", 0.1, True, False), ("b", 0.1, True, False)],
        failed_trials=0,
        cancelled_trials=0,
        sampling_label="sampled",
        degradation_threshold=0.05,
        multi_value_attribution=True,
    )
    assert any("Multi-tensor attribution caveat" in w for w in summary.warnings)


@pytest.mark.scientific
def test_fsci03_independent_hook_call_counters() -> None:
    model = torch.nn.Linear(4, 2)
    x = torch.ones((2, 4), dtype=torch.float32)
    y = torch.zeros(2, dtype=torch.long)
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        TensorDataset(x, y), batch_size=2
    )
    cfgs = [
        ActivationFaultConfig(
            target_module_name="", flat_index=0, bit_indices=[30], only_call_index=0
        ),
        ActivationFaultConfig(
            target_module_name="", flat_index=1, bit_indices=[30], only_call_index=0
        ),
    ]
    _, events = run_with_activation_faults(model, loader, cfgs, batch_size=2)
    assert len(events) == 2
    assert {e.flat_index for e in events} == {0, 1}
    assert all(e.call_index == 0 for e in events)


@pytest.mark.scientific
def test_fsci04_deterministic_replay_preserves_mode_and_targets(tmp_path: Path) -> None:
    adapter = PyTorchCNNAdapter("mobilenet_v3_small", weights_source="none", seed=1)
    model = adapter.load_model()
    manifest = adapter.inspect_model()
    tname = sorted(get_eligible_fp32_parameters(model))[0]
    det_plan = DeterministicBitFlipFaultModel(
        [
            PlannedFault(
                tensor_name=tname,
                flat_index=0,
                fault_kind="bit_flip",
                bit_indices=[30],
            )
        ],
        seed=5,
    ).generate_fault_plan(model, model_id=manifest.model_id, model_sha256=manifest.model_sha256)
    plan_path = tmp_path / "det_plan.json"
    plan_path.write_text(det_plan.model_dump_json(), encoding="utf-8")

    bcfg = BaselineConfig(
        model_name="mobilenet_v3_small",
        weights_source="none",
        dataset_kind="synthetic",
        max_samples=2,
        batch_size=2,
        seed=1,
    )
    replayed = replay_fault_plan(plan_path, bcfg, trial_id="det-replay")
    assert replayed.config.mode == "deterministic_bit_flip"
    assert len(replayed.config.targets) == 1
    assert len(replayed.fault_events) == 1


@pytest.mark.scientific
def test_fsci05_imagefolder_hash_detects_same_size_pixel_change(tmp_path: Path) -> None:
    folder = tmp_path / "imgs" / "n01440764"
    folder.mkdir(parents=True)
    img_path = folder / "sample.bmp"
    label_map = {"n01440764": 0}

    Image.new("RGB", (8, 8), (0, 0, 0)).save(img_path)
    h1 = (
        ImageFolderSynsetDatasetAdapter(tmp_path / "imgs", label_map)
        .get_dataset_identity()
        .dataset_sha256
    )
    Image.new("RGB", (8, 8), (255, 255, 255)).save(img_path)
    h2 = (
        ImageFolderSynsetDatasetAdapter(tmp_path / "imgs", label_map)
        .get_dataset_identity()
        .dataset_sha256
    )
    assert h1 != h2


@pytest.mark.unit
def test_fsci06_duplicate_bit_indices_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate bit index"):
        apply_bit_flips_uint32(float32_to_uint32(1.0), [30, 30])
    spec = INT8QuantizationSpec(
        dtype="int8", scheme="per_tensor_symmetric", scale=[0.1], zero_point=[0]
    )
    with pytest.raises(ValueError, match="Duplicate bit index"):
        inspect_int8_bit_flip(1, [7, 7], spec)
    with pytest.raises(ValidationError, match="Duplicate bit index"):
        ActivationFaultConfig(target_module_name="fc", flat_index=0, bit_indices=[3, 3])
    with pytest.raises(ValidationError, match="Duplicate bit index"):
        PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[2, 2])


@pytest.mark.unit
def test_fsci08_negative_seed_rejected_and_ci_overlap_warning(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        CampaignConfig(
            baseline=BaselineConfig(dataset_kind="synthetic", max_samples=2, batch_size=2), seed=-1
        )

    run_a = _make_run_dir(
        tmp_path / "a",
        campaign_id="a",
        target_tensors=["features.0.0.weight"],
        fail_rate=0.1,
        ci_lower=0.02,
        ci_upper=0.30,
    )
    run_b = _make_run_dir(
        tmp_path / "b",
        campaign_id="b",
        target_tensors=["features.0.0.weight"],
        fail_rate=0.05,
        ci_lower=0.01,
        ci_upper=0.24,
    )
    rep = compare_campaign_runs(run_a, run_b)
    assert rep.verdict == "IMPROVED"
    assert any("Uncertainty overlap" in w for w in rep.warnings)


@pytest.mark.unit
def test_fsci09_passport_tested_scope_matches_fault_mechanism(tmp_path: Path) -> None:
    act_run = _make_run_dir(
        tmp_path / "act",
        campaign_id="act",
        target_tensors=["head.weight"],
        fault_mechanism="software_simulated_activation_fault",
    )
    passport, _ = build_passport_from_run_dir(act_run)
    assert "activation faults" in passport.tested_scope[0].lower()
    assert "fp32 parameter" not in passport.tested_scope[0].lower()


@pytest.mark.unit
def test_fsci10_int8_scalar_matches_tensor_float32_dequantization() -> None:
    spec = INT8QuantizationSpec(
        dtype="int8", scheme="per_tensor_symmetric", scale=[0.1], zero_point=[0]
    )
    info = inspect_int8_bit_flip(1, 7, spec)
    t_before = torch.tensor([1], dtype=torch.int8)
    t_after = torch.tensor([info.after_raw_int], dtype=torch.int8)
    assert info.before_dequantized == float(dequantize_int8_tensor(t_before, spec).item())
    assert info.after_dequantized == float(dequantize_int8_tensor(t_after, spec).item())
    assert info.dequantized_delta == float(
        np.float32(info.after_dequantized) - np.float32(info.before_dequantized)
    )
