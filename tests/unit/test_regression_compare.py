"""Unit tests for WP-12.1 regression comparison and WP-12.4 benchmark comparability guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bitvigil.analysis import compare_campaign_runs
from bitvigil.bench import validate_benchmark_pair
from bitvigil.cli import main


def _write_fake_run(
    run_dir: Path,
    *,
    campaign_id: str,
    model_sha: str = "a" * 64,
    dataset_sha: str = "b" * 64,
    strategy: str = "stratified_by_layer",
    bits_per_value: int = 1,
    baseline_acc: float = 0.80,
    mean_d: float = 0.01,
    fail_rate: float = 0.0,
    wilson_upper: float = 0.24,
    nf_trials: int = 0,
    device: str = "cpu",
    num_trials: int = 12,
    target_tensors: list[str] | None = None,
    wilson_lower: float = 0.0,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    effective_targets = (
        target_tensors
        if target_tensors is not None
        else (
            ["features.0.0.weight"]
            if strategy in ("layer_restricted", "stratified_by_layer")
            else None
        )
    )
    files: dict[str, Any] = {
        "config.json": {
            "strategy": strategy,
            "values_per_trial": 1,
            "bits_per_value": bits_per_value,
            "bit_field": "any",
            "target_tensors": effective_targets,
            "degradation_threshold": 0.05,
            "confidence_level": 0.95,
        },
        "environment.json": {
            "bitvigil_version": "0.1.0.dev0",
            "os_name": "Windows",
            "machine": "AMD64",
        },
        "model_manifest.json": {"model_id": "mobilenet_v3_small", "model_sha256": model_sha},
        "dataset_manifest.json": {
            "dataset_sha256": dataset_sha,
            "preprocessing": {"crop_size": 224},
        },
        "baseline.json": {"accuracy": baseline_acc, "device": device},
        "summary.json": {
            "campaign_id": campaign_id,
            "fault_mechanism": "software_simulated_parameter_fault",
            "summary": {
                "completed_trials": num_trials,
                "accuracy_delta_stats": {"mean": mean_d},
                "failure_rate": {
                    "proportion": fail_rate,
                    "ci_lower": wilson_lower,
                    "ci_upper": wilson_upper,
                },
                "non_finite_trial_count": nf_trials,
            },
        },
    }
    import hashlib

    hash_lines: list[str] = []
    for name, payload in files.items():
        raw = json.dumps(payload).encode("utf-8")
        (run_dir / name).write_bytes(raw)
        hash_lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
    (run_dir / "manifest.sha256").write_bytes(("\n".join(hash_lines) + "\n").encode("utf-8"))
    return run_dir


@pytest.mark.unit
def test_regression_compare_unchanged_regressed_improved(tmp_path: Path) -> None:
    run_a = _write_fake_run(tmp_path / "a", campaign_id="v1")
    run_same = _write_fake_run(tmp_path / "same", campaign_id="v1-replay")
    rep_same = compare_campaign_runs(run_a, run_same)
    assert rep_same.comparable is True
    assert rep_same.comparison_kind == "same_model_replay"
    assert rep_same.verdict == "UNCHANGED"

    run_worse = _write_fake_run(
        tmp_path / "worse",
        campaign_id="v2-bad",
        model_sha="c" * 64,
        baseline_acc=0.72,
        mean_d=0.10,
        fail_rate=0.25,
        nf_trials=2,
    )
    rep_worse = compare_campaign_runs(run_a, run_worse)
    assert rep_worse.comparable is True
    assert rep_worse.comparison_kind == "model_version_comparison"
    assert rep_worse.verdict == "REGRESSED"
    assert rep_worse.deltas.baseline_accuracy_delta == pytest.approx(-0.08)
    assert rep_worse.deltas.non_finite_trials_delta == 2

    run_better = _write_fake_run(
        tmp_path / "better",
        campaign_id="v2-good",
        model_sha="d" * 64,
        baseline_acc=0.85,
        mean_d=0.0,
    )
    rep_better = compare_campaign_runs(run_a, run_better)
    assert rep_better.verdict == "IMPROVED"
    assert (
        main(
            [
                "campaign",
                "compare",
                "--baseline-run",
                str(run_a),
                "--candidate-run",
                str(run_better),
            ]
        )
        == 0
    )


@pytest.mark.unit
def test_incomparable_runs_rejected_by_regression_and_benchmark_guard(tmp_path: Path) -> None:
    run_a = _write_fake_run(tmp_path / "a", campaign_id="a")
    run_diff_ds = _write_fake_run(
        tmp_path / "b",
        campaign_id="b",
        dataset_sha="f" * 64,
        bits_per_value=3,
        device="cuda",
    )
    rep = compare_campaign_runs(run_a, run_diff_ds)
    assert rep.comparable is False
    assert rep.verdict == "INCOMPARABLE"

    guard = validate_benchmark_pair(run_a, run_diff_ds)
    assert guard.comparable is False
    assert any("dataset_sha256" in m for m in guard.blocking_mismatches)
    assert any("bits_per_value" in m for m in guard.blocking_mismatches)
    assert any("device" in w for w in guard.warnings)

    assert (
        main(["benchmark", "validate-pair", "--run-a", str(run_a), "--run-b", str(run_diff_ds)])
        == 2
    )
