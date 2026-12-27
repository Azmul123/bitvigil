"""Integration tests for Phase 3 fault trials and replay on MobileNetV3-Small."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bitvigil.cli import main
from bitvigil.config import BaselineConfig, FaultTrialConfig
from bitvigil.faults import PlannedFault, replay_fault_plan, run_fault_trial


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


@pytest.mark.integration
def test_mobilenet_no_fault_and_exponent_flip_replay_with_manifest(tmp_path: Path) -> None:
    base_cfg = BaselineConfig(
        experiment_name="mobilenet-fault-smoke",
        model_name="mobilenet_v3_small",
        weights_source="none",
        dataset_kind="synthetic",
        batch_size=2,
        max_samples=2,
        seed=42,
    )

    # 1. No-fault identity check
    no_fault_res = run_fault_trial(
        FaultTrialConfig(trial_id="no-fault", baseline=base_cfg, mode="no_fault")
    )
    assert no_fault_res.original_model_unchanged is True
    assert no_fault_res.comparison.accuracy_delta_abs == 0.0
    assert len(no_fault_res.fault_events) == 0

    # 2. Deterministic exponent bit flip (bit 30) on first conv weight
    fault_cfg = FaultTrialConfig(
        trial_id="det-exp",
        baseline=base_cfg,
        mode="deterministic_bit_flip",
        fault_kind="bit_flip",
        targets=[
            PlannedFault(
                tensor_name="features.0.0.weight",
                flat_index=0,
                fault_kind="bit_flip",
                bit_indices=[30],
            )
        ],
    )
    out_dir = tmp_path / "run_exp"
    res = run_fault_trial(fault_cfg, output_dir=out_dir)
    assert res.original_model_unchanged is True
    assert len(res.fault_events) == 1
    assert res.fault_events[0].bit_fields == ["exponent"]
    assert res.fault_events[0].after_hex != res.fault_events[0].before_hex

    # Verify manifest.sha256 & strict RFC 8259 JSON
    for line in (out_dir / "manifest.sha256").read_text(encoding="utf-8").strip().splitlines():
        expected, name = line.split("  ", 1)
        raw = (out_dir / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)

    # 3. Exact replay from saved fault_plan.json
    replayed = replay_fault_plan(out_dir / "fault_plan.json", base_cfg, trial_id="replay-exp")
    assert replayed.original_model_unchanged is True
    assert replayed.fault_events[0].before_hex == res.fault_events[0].before_hex
    assert replayed.fault_events[0].after_hex == res.fault_events[0].after_hex
    assert replayed.faulted_metrics.accuracy == res.faulted_metrics.accuracy
    assert (
        replayed.faulted_metrics.non_finite_prediction_count
        == res.faulted_metrics.non_finite_prediction_count
    )


@pytest.mark.integration
def test_cli_fault_inspect_fp32_json(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["fault", "inspect-fp32", "--value", "1.0", "--bit", "30", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert payload["bit_field"] == "exponent"
    assert payload["after_class"] == "pos_inf"
    assert payload["after_value"] is None
