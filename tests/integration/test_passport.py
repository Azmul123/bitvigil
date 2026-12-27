"""Integration tests for Reliability Passport JSON/PDF export and integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bitvigil.campaigns import run_campaign
from bitvigil.cli import main
from bitvigil.config import BaselineConfig, CampaignConfig
from bitvigil.gates import NON_CERTIFICATION_WARNING, evaluate_release_gate
from bitvigil.mission import MissionProfile
from bitvigil.reports import build_passport, export_passport


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


@pytest.mark.integration
def test_passport_json_pdf_and_manifest_match_campaign_data(tmp_path: Path) -> None:
    camp_cfg = CampaignConfig(
        campaign_id="passport-smoke",
        baseline=BaselineConfig(
            experiment_name="p-base",
            model_name="mobilenet_v3_small",
            weights_source="none",
            dataset_kind="synthetic",
            batch_size=2,
            max_samples=2,
            seed=9,
        ),
        strategy="no_fault",
        num_trials=2,
        seed=9,
        bootstrap_resamples=100,
    )
    camp_dir = tmp_path / "campaign"
    campaign = run_campaign(camp_cfg, output_dir=camp_dir)
    profile = MissionProfile(
        profile_id="smoke-prof",
        name="Smoke",
        intended_application="Unit testing",
        min_completed_trials=2,
    )
    gate = evaluate_release_gate(profile, campaign)
    passport = build_passport(campaign, mission_profile=profile, gate_report=gate)

    out_dir = tmp_path / "passport"
    written = export_passport(passport, out_dir, export_pdf=True)

    assert written["json"].is_file()
    assert written["pdf"].is_file()
    assert written["manifest"].is_file()

    # PDF magic bytes & non-trivial size
    pdf_bytes = written["pdf"].read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000

    # Strict RFC 8259 JSON & value parity with raw campaign
    data = json.loads(written["json"].read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert data["experiment_id"] == "passport-smoke"
    assert data["model_identity"]["model_sha256"] == campaign.model_manifest.model_sha256
    assert data["baseline_results"]["accuracy"] == campaign.baseline_metrics.accuracy
    assert data["release_gate"]["overall_outcome"] == "PASS"
    assert data["non_certification_warning"] == NON_CERTIFICATION_WARNING
    assert len(data["untested_scope"]) >= 1

    # Verify passport_manifest.sha256
    for line in written["manifest"].read_text(encoding="utf-8").strip().splitlines():
        expected, filename = line.split("  ", 1)
        assert hashlib.sha256((out_dir / filename).read_bytes()).hexdigest() == expected

    # CLI report export roundtrip from saved run directory with hydrated profile/gate/mitigation
    mp_path = tmp_path / "mission_profile.json"
    mp_path.write_text(json.dumps(profile.model_dump(mode="json")), encoding="utf-8")
    gate_path = tmp_path / "release_gate.json"
    gate_path.write_text(json.dumps(gate.model_dump(mode="json")), encoding="utf-8")
    mit_path = tmp_path / "mitigation_results.json"
    mit_payload = [
        {
            "mitigation_name": "sha256_checksum_detection",
            "baseline_accuracy": 0.5,
            "unprotected_accuracy": 0.0,
            "protected_accuracy": 0.0,
            "recovery_fraction": 0.0,
            "baseline_non_finite_predictions": 0,
            "unprotected_non_finite_predictions": 1,
            "protected_non_finite_predictions": 1,
            "faults_detected": 1,
            "repair_attempted": False,
            "overhead": {
                "unprotected_latency_ms_per_sample": 1.0,
                "protected_latency_ms_per_sample": 1.1,
                "latency_overhead_ratio": 0.1,
                "extra_memory_bytes": 64,
            },
            "limitations": ["Detects only; does not repair."],
            "recommendation_note": "Smoke note.",
        }
    ]
    mit_path.write_text(json.dumps(mit_payload), encoding="utf-8")

    cli_out = tmp_path / "cli_passport"
    assert (
        main(
            [
                "report",
                "export",
                "--run-dir",
                str(camp_dir),
                "--output-dir",
                str(cli_out),
                "--mission-profile",
                str(mp_path),
                "--mitigation-report",
                str(mit_path),
                "--gate-report",
                str(gate_path),
            ]
        )
        == 0
    )
    assert (cli_out / "passport.pdf").is_file()
    assert (cli_out / "passport.pdf").read_bytes().startswith(b"%PDF-")
    hydrated = json.loads((cli_out / "passport.json").read_text(encoding="utf-8"))
    assert hydrated["mission_profile"]["profile_id"] == "smoke-prof"
    assert hydrated["release_gate"]["overall_outcome"] == "PASS"
    assert len(hydrated["mitigation_comparisons"]) == 1
    assert len(hydrated["per_trial_outcomes"]) == 2
