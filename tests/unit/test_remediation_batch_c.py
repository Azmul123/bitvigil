"""Regression tests for Remediation Batch C (F-SEC-05, F-SEC-06, F-ARCH-04, F-ARCH-07)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from bitvigil.campaigns import run_campaign
from bitvigil.cli import main
from bitvigil.config import BaselineConfig, CampaignConfig
from bitvigil.mitigation import MitigationOverhead, MitigationResult
from bitvigil.models import (
    UnsupportedModelFormatError,
    safe_load_state_dict,
    safe_save_state_dict_safetensors,
)
from bitvigil.reports import build_passport, build_passport_from_run_dir
from bitvigil.sdk import Experiment
from bitvigil.utils import load_yaml_safe


@pytest.mark.unit
def test_fsec05_yaml_and_weight_size_limits(tmp_path: Path) -> None:
    cfg_path = tmp_path / "big.yaml"
    cfg_path.write_text("a: " + ("x" * 200) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds size limit"):
        load_yaml_safe(cfg_path, max_bytes=64)
    # Normal limit succeeds
    assert "a" in load_yaml_safe(cfg_path)

    w_path = tmp_path / "tiny.safetensors"
    safe_save_state_dict_safetensors({"w": torch.zeros(16, dtype=torch.float32)}, w_path)
    with pytest.raises(UnsupportedModelFormatError, match="exceeds max_bytes limit"):
        safe_load_state_dict(w_path, max_bytes=16)
    loaded = safe_load_state_dict(w_path)
    assert "w" in loaded


@pytest.mark.integration
def test_fsec06_farch04_farch07_passport_redaction_mitigation_and_typed_csv(
    tmp_path: Path,
) -> None:
    camp_cfg = CampaignConfig(
        campaign_id="batch-c-passport",
        baseline=BaselineConfig(
            experiment_name="bc-base",
            model_name="mobilenet_v3_small",
            weights_source="none",
            dataset_kind="synthetic",
            batch_size=2,
            max_samples=2,
            seed=5,
        ),
        strategy="uniform_random",
        num_trials=2,
        seed=5,
        bootstrap_resamples=50,
    )
    run_dir = tmp_path / "run"
    campaign = run_campaign(camp_cfg, output_dir=run_dir)

    # F-ARCH-07: hydrated per_trial_outcomes must use typed values, not raw CSV strings
    hydrated, _ = build_passport_from_run_dir(run_dir)
    t0 = hydrated.per_trial_outcomes[0]
    assert isinstance(t0["trial_index"], int)
    assert isinstance(t0["seed"], int)
    assert isinstance(t0["baseline_accuracy"], float)
    assert isinstance(t0["is_failure"], bool)
    assert isinstance(t0["target_tensors"], list)
    assert isinstance(t0["bit_indices"], list)

    # F-SEC-06: path redaction strips local filesystem paths
    redacted, _ = build_passport_from_run_dir(run_dir, redact_paths=True)
    assert redacted.dataset_identity["source"] == "<REDACTED_PATH>"
    assert redacted.environment["python_executable"] == "<REDACTED_PATH>"
    assert str(tmp_path) not in redacted.reproducibility_instructions
    assert "<REDACTED_PATH>" in redacted.reproducibility_instructions

    # CLI --redact-paths roundtrip
    out_cli = tmp_path / "cli_redacted"
    assert (
        main(
            [
                "report",
                "export",
                "--run-dir",
                str(run_dir),
                "--output-dir",
                str(out_cli),
                "--format",
                "json",
                "--redact-paths",
            ]
        )
        == 0
    )
    cli_json = json.loads((out_cli / "passport.json").read_text(encoding="utf-8"))
    assert cli_json["environment"]["python_executable"] == "<REDACTED_PATH>"

    # F-ARCH-04: Experiment.export_passport forwards mitigation_results
    exp = Experiment.from_config(camp_cfg)
    exp.run()
    mit = MitigationResult(
        mitigation_name="sha256_checksum_detection",
        baseline_accuracy=0.5,
        unprotected_accuracy=0.5,
        protected_accuracy=0.5,
        recovery_fraction=None,
        baseline_non_finite_predictions=0,
        unprotected_non_finite_predictions=0,
        protected_non_finite_predictions=0,
        faults_detected=0,
        repair_attempted=False,
        overhead=MitigationOverhead(
            unprotected_latency_ms_per_sample=1.0,
            protected_latency_ms_per_sample=1.0,
            latency_overhead_ratio=0.0,
            extra_memory_bytes=64,
        ),
        limitations=["Detects only."],
        recommendation_note="Test.",
    )
    sdk_out = tmp_path / "sdk_out"
    exp.export_passport(
        sdk_out,
        export_pdf=False,
        mitigation_results=[mit],
        redact_paths=True,
    )
    sdk_json = json.loads((sdk_out / "passport.json").read_text(encoding="utf-8"))
    assert len(sdk_json["mitigation_comparisons"]) == 1
    assert sdk_json["environment"]["python_executable"] == "<REDACTED_PATH>"

    # Direct build_passport redaction check
    direct = build_passport(campaign, mitigation_results=[mit], redact_paths=True)
    assert direct.environment["python_executable"] == "<REDACTED_PATH>"
