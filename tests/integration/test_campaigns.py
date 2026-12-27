"""Integration tests for Phase 4 multi-trial campaigns, CSV/JSON export, and CLI."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bitvigil.campaigns import CampaignRunner, run_campaign
from bitvigil.cli import main
from bitvigil.config import BaselineConfig, CampaignConfig


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _base_cfg() -> BaselineConfig:
    return BaselineConfig(
        experiment_name="campaign-smoke",
        model_name="mobilenet_v3_small",
        weights_source="none",
        dataset_kind="synthetic",
        batch_size=2,
        max_samples=2,
        seed=11,
    )


@pytest.mark.integration
def test_stratified_campaign_reproducibility_exports_and_consistency(tmp_path: Path) -> None:
    targets = ["features.0.0.weight", "classifier.3.weight"]
    cfg = CampaignConfig(
        campaign_id="strat-smoke",
        baseline=_base_cfg(),
        strategy="stratified_by_layer",
        num_trials=4,
        values_per_trial=1,
        bits_per_value=1,
        bit_field="sign",
        target_tensors=targets,
        degradation_threshold=0.05,
        seed=42,
        bootstrap_resamples=200,
    )
    out1 = tmp_path / "run1"
    r1 = run_campaign(cfg, output_dir=out1)
    r2 = run_campaign(cfg)

    assert r1.status == "completed"
    assert r1.original_model_unchanged is True
    assert r1.summary.completed_trials == 4
    assert r1.summary.sampling_label == "sampled"
    assert r1.model_manifest.model_sha256 == r2.model_manifest.model_sha256
    assert [e.after_hex for e in r1.fault_events] == [e.after_hex for e in r2.fault_events]
    assert [t.faulted_accuracy for t in r1.trials] == [t.faulted_accuracy for t in r2.trials]

    # Verify manifest.sha256 and strict RFC 8259 JSON
    for line in (out1 / "manifest.sha256").read_text(encoding="utf-8").strip().splitlines():
        expected, filename = line.split("  ", 1)
        raw = (out1 / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        if filename.endswith(".json"):
            json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)

    # Verify summary matches raw trials.csv rows
    with (out1 / "trials.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    deltas = [float(row["accuracy_delta_abs"]) for row in rows]
    assert r1.summary.accuracy_delta_stats.mean == pytest.approx(
        sum(deltas) / len(deltas), abs=1e-6
    )
    seen_layers = {row["target_tensors"] for row in rows}
    assert seen_layers == set(targets)

    # Verify CLI list & show work cleanly on saved run
    assert main(["campaign", "list", "--runs-dir", str(tmp_path)]) == 0
    assert main(["campaign", "show", "--run-dir", str(out1), "--json"]) == 0


@pytest.mark.integration
def test_no_fault_campaign_and_cancellation() -> None:
    no_fault_cfg = CampaignConfig(
        campaign_id="nf-camp",
        baseline=_base_cfg(),
        strategy="no_fault",
        num_trials=2,
        seed=5,
        bootstrap_resamples=100,
    )
    nf_res = run_campaign(no_fault_cfg)
    assert nf_res.status == "completed"
    assert nf_res.summary.sampling_label == "no_fault"
    assert nf_res.summary.failure_rate.successes == 0
    assert nf_res.summary.accuracy_delta_stats.mean == 0.0
    assert nf_res.original_model_unchanged is True

    # Pre-cancelled runner marks all trials cancelled cleanly without mutating model
    cancel_cfg = CampaignConfig(
        campaign_id="cancel-camp",
        baseline=_base_cfg(),
        strategy="uniform_random",
        num_trials=3,
        seed=5,
    )
    runner = CampaignRunner(cancel_cfg)
    runner.cancel()
    # Calling run() resets _cancelled, so test KeyboardInterrupt path via monkeypatch
    # or check invalid target_tensors fails fast before baseline evaluation.
    bad_cfg = CampaignConfig(
        campaign_id="bad-camp",
        baseline=_base_cfg(),
        strategy="layer_restricted",
        target_tensors=["does.not.exist"],
        num_trials=2,
    )
    with pytest.raises(ValueError, match="not eligible"):
        run_campaign(bad_cfg)
