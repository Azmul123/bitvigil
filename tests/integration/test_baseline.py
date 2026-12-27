"""Integration tests for reproducible clean baseline evaluation (Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from bitvigil.baseline import run_baseline
from bitvigil.cli import main
from bitvigil.config import BaselineConfig
from bitvigil.metrics import evaluate_classification_model


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant encountered: {token}")


@pytest.mark.integration
def test_baseline_run_is_reproducible_and_preserves_model(tmp_path: Path) -> None:
    cfg = BaselineConfig(
        experiment_name="phase2-smoke",
        model_name="mobilenet_v3_small",
        weights_source="none",
        dataset_kind="synthetic",
        batch_size=4,
        max_samples=4,
        seed=42,
    )
    out_dir = tmp_path / "run1"
    res1 = run_baseline(cfg, output_dir=out_dir)
    res2 = run_baseline(cfg)

    assert res1.original_model_unchanged is True
    assert res1.model_manifest.model_sha256 == res2.model_manifest.model_sha256
    assert res1.dataset_manifest.dataset_sha256 == res2.dataset_manifest.dataset_sha256
    assert res1.metrics.accuracy == res2.metrics.accuracy
    assert res1.metrics.top5_accuracy == res2.metrics.top5_accuracy
    assert res1.metrics.non_finite_prediction_count == 0

    for expected in (
        "config.json",
        "environment.json",
        "model_manifest.json",
        "dataset_manifest.json",
        "baseline.json",
        "manifest.sha256",
    ):
        assert (out_dir / expected).is_file()

    # Verify strict RFC 8259 JSON export and manifest.sha256 integrity.
    import hashlib

    parsed = json.loads(
        (out_dir / "baseline.json").read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
    )
    assert parsed["original_model_unchanged"] is True
    for line in (out_dir / "manifest.sha256").read_text(encoding="utf-8").strip().splitlines():
        expected_hash, filename = line.split("  ", 1)
        actual_hash = hashlib.sha256((out_dir / filename).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {filename}"


@pytest.mark.integration
def test_evaluate_tracks_non_finite_logits_explicitly() -> None:
    class _NanModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((x.shape[0], 3), dtype=torch.float32)
            out[0, 0] = float("nan")
            out[1, 1] = float("inf")
            out[2, 2] = 5.0
            return out

    ds = TensorDataset(torch.zeros((3, 4)), torch.tensor([0, 1, 2], dtype=torch.long))
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(ds, batch_size=3)
    metrics = evaluate_classification_model(_NanModel(), loader, batch_size=3)
    assert metrics.non_finite_prediction_count == 2
    assert metrics.non_finite_loss_count == 2
    assert metrics.mean_cross_entropy_loss is not None
    assert metrics.mean_cross_entropy_loss >= 0.0
    assert metrics.accuracy == pytest.approx(1 / 3, abs=1e-5)


@pytest.mark.integration
def test_cli_model_inspect_spec_only_and_baseline_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["model", "inspect", "--spec-only", "--json"]) == 0
    spec = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert spec["name"] == "mobilenet_v3_small"
    assert spec["approx_weights_mb"] == 9.8

    cfg_path = tmp_path / "baseline.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "experiment_name: cli-smoke",
                "model_name: mobilenet_v3_small",
                "weights_source: none",
                "dataset_kind: synthetic",
                "batch_size: 2",
                "max_samples: 2",
                "seed: 7",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"
    exit_code = main(
        ["baseline", "run", "--config", str(cfg_path), "--output-dir", str(out_dir), "--json"]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert payload["original_model_unchanged"] is True
    assert (out_dir / "manifest.sha256").is_file()
