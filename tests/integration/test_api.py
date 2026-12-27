"""Integration tests for FastAPI routes, SQLite sync, and security boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bitvigil.api import create_app
from bitvigil.campaigns import run_campaign
from bitvigil.config import BaselineConfig, CampaignConfig


@pytest.mark.integration
def test_api_health_models_inspectors_and_experiment_endpoints(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "bitvigil.db"

    camp = run_campaign(
        CampaignConfig(
            campaign_id="api-test-camp",
            baseline=BaselineConfig(
                experiment_name="api-base",
                model_name="mobilenet_v3_small",
                weights_source="none",
                dataset_kind="synthetic",
                batch_size=2,
                max_samples=2,
                seed=3,
            ),
            strategy="no_fault",
            num_trials=2,
            seed=3,
            bootstrap_resamples=100,
        ),
        output_dir=runs_dir / "api-test-camp",
    )

    app = create_app(runs_dir=runs_dir, db_path=db_path)
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    models = client.get("/api/v1/models").json()
    assert any(m["name"] == "mobilenet_v3_small" for m in models)

    fp32 = client.post("/api/v1/faults/inspect-fp32", json={"value": 1.0, "bit_index": 30})
    assert fp32.status_code == 200
    assert fp32.json()["after_class"] == "pos_inf"
    assert fp32.json()["after_value"] is None

    bad_fp32 = client.post("/api/v1/faults/inspect-fp32", json={"value": 1.0, "bit_index": 99})
    assert bad_fp32.status_code == 422

    int8 = client.post(
        "/api/v1/faults/inspect-int8",
        json={"raw_int": 0, "bit_index": 7, "dtype": "int8", "scale": 0.1, "zero_point": 0},
    )
    assert int8.status_code == 200
    assert int8.json()["after_raw_int"] == -128

    exps = client.get("/api/v1/experiments").json()
    assert len(exps) == 1
    assert exps[0]["experiment_id"] == "api-test-camp"
    assert exps[0]["completed_trials"] == 2

    detail = client.get("/api/v1/experiments/api-test-camp")
    assert detail.status_code == 200
    assert detail.json()["model_manifest"]["model_sha256"] == camp.model_manifest.model_sha256

    passport = client.get("/api/v1/experiments/api-test-camp/passport")
    assert passport.status_code == 200
    assert passport.json()["experiment_id"] == "api-test-camp"

    # Path traversal blocked
    assert client.get("/api/v1/experiments/..%2Fetc").status_code in (400, 404)
    assert client.get("/api/v1/experiments/nonexistent").status_code == 404

    val_ok = client.post(
        "/api/v1/experiments/validate",
        json={"campaign_id": "v1", "baseline": {"model_name": "mobilenet_v3_small"}},
    )
    assert val_ok.status_code == 200
    assert val_ok.json()["valid"] is True
