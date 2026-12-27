"""Integration tests for the stabilized Python SDK and BitVigil Bench recipes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bitvigil import BaselineConfig, CampaignConfig, Experiment, MissionProfile
from bitvigil.bench import discover_recipes, run_recipe
from bitvigil.cli import main


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


@pytest.mark.integration
def test_sdk_experiment_end_to_end_and_passport(tmp_path: Path) -> None:
    cfg = CampaignConfig(
        campaign_id="sdk-smoke",
        baseline=BaselineConfig(
            experiment_name="sdk-base",
            model_name="mobilenet_v3_small",
            weights_source="none",
            dataset_kind="synthetic",
            batch_size=2,
            max_samples=2,
            seed=1,
        ),
        strategy="no_fault",
        num_trials=2,
        seed=1,
        bootstrap_resamples=100,
    )
    exp = Experiment.from_config(cfg)
    result = exp.run(output_dir=tmp_path / "run")
    assert result.original_model_unchanged is True

    profile = MissionProfile(
        profile_id="sdk-prof",
        name="SDK Smoke",
        intended_application="SDK test",
        min_completed_trials=2,
    )
    gate = exp.evaluate_gate(profile)
    assert gate.overall_outcome == "PASS"

    written = exp.export_passport(
        tmp_path / "passport",
        export_pdf=False,
        mission_profile=profile,
        gate_report=gate,
    )
    assert written["json"].is_file()
    assert written["manifest"].is_file()


@pytest.mark.integration
def test_benchmark_recipes_discover_run_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipes = discover_recipes(Path("benchmarks/recipes"))
    ids = {r.recipe_id for _, r in recipes}
    assert "synthetic-smoke-v1" in ids
    assert "mobilenetv3-imagenette320-stratified-v1" in ids

    recipe, res = run_recipe("synthetic-smoke-v1", output_dir=tmp_path / "bench_out")
    assert recipe.recipe_id == "synthetic-smoke-v1"
    assert res.status == "completed"
    assert res.original_model_unchanged is True
    assert (tmp_path / "bench_out" / "manifest.sha256").is_file()

    assert main(["benchmark", "list"]) == 0
    assert "synthetic-smoke-v1" in capsys.readouterr().out

    cli_out = tmp_path / "bench_cli"
    assert (
        main(
            [
                "benchmark",
                "run",
                "--recipe",
                "synthetic-smoke-v1",
                "--output-dir",
                str(cli_out),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert payload["recipe_id"] == "synthetic-smoke-v1"
