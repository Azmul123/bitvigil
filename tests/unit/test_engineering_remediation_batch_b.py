"""Regression tests for Engineering Remediation Batch B."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from bitvigil.analysis import compare_campaign_runs
from bitvigil.api import MetadataStore, create_app
from bitvigil.api.app import is_loopback_host
from bitvigil.cli import main
from bitvigil.reports import ReliabilityPassport, export_passport
from bitvigil.storage import RunIntegrityError, verify_run_manifest, write_run_bundle


def _create_verified_run(run_dir: Path, campaign_id: str = "b-test") -> Path:
    json_files: dict[str, Any] = {
        "config.json": {
            "strategy": "uniform_random",
            "values_per_trial": 1,
            "bits_per_value": 1,
            "bit_field": "any",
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
            "fault_mechanism": "software_simulated_parameter_fault",
            "original_model_unchanged": True,
            "summary": {
                "total_trials_planned": 2,
                "completed_trials": 2,
                "failed_trials": 0,
                "cancelled_trials": 0,
                "sampling_label": "sampled",
                "accuracy_delta_stats": {"mean": 0.01, "median": 0.0, "max": 0.02},
                "failure_rate": {
                    "proportion": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.65,
                    "note": "0/2",
                },
                "non_finite_trial_count": 0,
                "layer_summaries": [],
                "warnings": [],
            },
        },
    }
    csv_files = {
        "trials.csv": (
            ("trial_id", "num_fault_events", "wall_time_sec"),
            [{"trial_id": "t0", "num_fault_events": 1, "wall_time_sec": 0.01}],
        )
    }
    return write_run_bundle(run_dir, json_files=json_files, csv_files=csv_files)


@pytest.mark.unit
def test_fsec02_manifest_verification_valid_missing_tampered_and_traversal(tmp_path: Path) -> None:
    run_dir = _create_verified_run(tmp_path / "good")
    verified = verify_run_manifest(run_dir, required_files=("summary.json", "trials.csv"))
    assert "summary.json" in verified and "trials.csv" in verified

    # Missing manifest fails loudly without leaking full host path
    no_man = _create_verified_run(tmp_path / "no_man")
    (no_man / "manifest.sha256").unlink()
    with pytest.raises(RunIntegrityError, match="Missing required") as exc_miss:
        verify_run_manifest(no_man)
    assert str(tmp_path) not in str(exc_miss.value)

    # Tampered JSON rejected by both verifier and compare_campaign_runs
    tampered = _create_verified_run(tmp_path / "tampered")
    (tampered / "baseline.json").write_text('{"accuracy": 0.99}', encoding="utf-8")
    with pytest.raises(RunIntegrityError, match="SHA-256 mismatch") as exc_tamp:
        compare_campaign_runs(run_dir, tampered)
    assert str(tmp_path) not in str(exc_tamp.value)

    # Path traversal entry inside manifest rejected
    trav = _create_verified_run(tmp_path / "trav")
    fake_hash = hashlib.sha256(b"x").hexdigest()
    (trav / "manifest.sha256").write_text(f"{fake_hash}  ../secret.json\n", encoding="utf-8")
    with pytest.raises(RunIntegrityError, match="Unsafe filename"):
        verify_run_manifest(trav)


@pytest.mark.unit
def test_farch06_passport_pdf_escapes_special_chars_and_long_layers(tmp_path: Path) -> None:
    long_layers = [
        {
            "tensor_name": (
                f"encoder.layers.{i}.self_attention.very_long_projection_name_"
                "component_alpha_beta_gamma.weight"
            ),
            "trial_count": 2,
            "degradation_stats": {"mean": 0.01},
            "failure_count": 0,
            "non_finite_trial_count": 0,
        }
        for i in range(15)
    ]
    passport = ReliabilityPassport(
        experiment_id='exp <alpha> & "beta"',
        generated_at_utc="2026-12-27T00:00:00+00:00",
        model_identity={
            "model_id": "m",
            "architecture": "A",
            "weights_source": "none",
            "weights_id": None,
            "total_parameters": 10,
            "dtypes": ["torch.float32"],
            "model_sha256": "a" * 64,
            "original_model_unchanged": True,
        },
        dataset_identity={
            "name": "ds <v1> & friends",
            "split": "val",
            "sample_count": 2,
            "dataset_sha256": "b" * 64,
            "license_notes": "CC <test> & terms",
            "preprocessing": {"note": "x < y & z > 0"},
        },
        environment={},
        baseline_results={"accuracy": 0.5, "top5_accuracy": None, "mean_cross_entropy_loss": 1.0},
        fault_scenarios={},
        fault_injection_summary={
            "status": "completed",
            "completed_trials": 2,
            "total_trials_planned": 2,
            "failed_trials": 0,
            "cancelled_trials": 0,
            "sampling_label": "sampled",
            "non_finite_trial_count": 0,
        },
        layer_vulnerability=long_layers,
        statistical_analysis={
            "failure_rate": {"note": "0 < 1 & ok"},
            "accuracy_delta_stats": {"mean": 0.01, "median": 0.01, "max": 0.02},
        },
        resource_overhead={},
        reproducibility_instructions="Run with <config> & --seed 1",
        tested_scope=["scope <1> & 2"],
        untested_scope=["untested <A> & B"],
        warnings=["Warning: acc < 0.5 & loss > 2.0"],
    )
    out = export_passport(passport, tmp_path / "pdf_out", export_pdf=True)
    assert out["pdf"].is_file()
    assert out["pdf"].read_bytes().startswith(b"%PDF-")


@pytest.mark.unit
def test_fsec03_loopback_detection_and_non_loopback_warning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("192.168.1.5") is False

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    code = main(
        [
            "api",
            "serve",
            "--host",
            "0.0.0.0",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--db-path",
            str(tmp_path / "test.db"),
        ]
    )
    assert code == 0
    err = capsys.readouterr().err
    assert "WARNING" in err and "non-loopback" in err and "NO authentication" in err


@pytest.mark.integration
def test_fsec04_sqlite_close_duplicates_and_tampered_api_409(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _create_verified_run(runs_dir / "run_one", campaign_id="dup-id")
    _create_verified_run(runs_dir / "run_two", campaign_id="dup-id")
    _create_verified_run(runs_dir / "tampered", campaign_id="tampered-id")
    (runs_dir / "tampered" / "baseline.json").write_text('{"accuracy": 0.99}', encoding="utf-8")

    db_path = tmp_path / "cleanup.db"
    with MetadataStore(db_path) as store:
        synced = store.sync_from_runs_dir(runs_dir)
        assert synced == 2  # duplicate skipped safely (not overwritten)
        row = store.get_experiment("dup-id")
        assert row is not None and row.run_dir.endswith("run_one")
    # Engine disposed -> file must be removable cleanly on Windows!
    db_path.unlink()
    assert not db_path.exists()

    app = create_app(runs_dir=runs_dir, db_path=tmp_path / "api.db")
    try:
        client = TestClient(app)
        resp_tamp = client.get("/api/v1/experiments/tampered-id")
        assert resp_tamp.status_code == 409
        assert "SHA-256 mismatch" in resp_tamp.json()["detail"]

        # Remove file after indexing -> returns 404 JSON instead of 500 traceback
        assert client.get("/api/v1/experiments/dup-id").status_code == 200
        (runs_dir / "run_one" / "summary.json").unlink()
        missing_resp = client.get("/api/v1/experiments/dup-id")
        assert missing_resp.status_code in (404, 409)
    finally:
        app.state.store.close()
    # Ensure closed cleanly so Windows allows immediate deletion
    (tmp_path / "api.db").unlink()


@pytest.mark.unit
def test_farch02_doctor_and_version_do_not_require_torch_import() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "import bitvigil.cli as cli; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
        "assert cli.main(['plugin', 'list', '--json']) == 0; "
        "assert 'torch' not in sys.modules, 'torch imported by plugin list!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert json.loads(proc.stdout.strip()) == []
