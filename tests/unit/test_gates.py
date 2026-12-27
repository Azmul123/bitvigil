"""Unit tests covering PASS, FAIL, and INSUFFICIENT_EVIDENCE Release Gate outcomes."""

from __future__ import annotations

import pytest

from bitvigil.adapters.base import DatasetManifest
from bitvigil.campaigns import CampaignResult
from bitvigil.config import BaselineConfig, CampaignConfig
from bitvigil.gates import NON_CERTIFICATION_WARNING, evaluate_release_gate
from bitvigil.metrics import BaselineMetrics
from bitvigil.mission import MissionProfile
from bitvigil.models import ModelManifest
from bitvigil.provenance import capture_environment
from bitvigil.statistics import summarize_campaign_trials


def _make_campaign(
    *,
    baseline_acc: float = 0.80,
    deltas: list[float] | None = None,
    failures: list[bool] | None = None,
    nf_flags: list[bool] | None = None,
    status: str = "completed",
    intact: bool = True,
) -> CampaignResult:
    d_list = deltas if deltas is not None else [0.0] * 12
    f_list = failures if failures is not None else [False] * len(d_list)
    nf_list = nf_flags if nf_flags is not None else [False] * len(d_list)

    base_cfg = BaselineConfig(model_name="mobilenet_v3_small", weights_source="none")
    camp_cfg = CampaignConfig(
        campaign_id="gate-test",
        baseline=base_cfg,
        strategy="uniform_random",
        num_trials=max(len(d_list), 1),
    )
    summary = summarize_campaign_trials(
        total_trials_planned=camp_cfg.num_trials,
        completed_deltas=d_list,
        completed_failures=f_list,
        completed_non_finite_flags=nf_list,
        per_tensor_records=[],
        failed_trials=0,
        cancelled_trials=0 if status == "completed" else 2,
        sampling_label="sampled",
        degradation_threshold=0.05,
        bootstrap_resamples=100,
    )
    return CampaignResult(
        campaign_id="gate-test",
        status=status,  # type: ignore[arg-type]
        config=camp_cfg,
        environment=capture_environment(),
        model_manifest=ModelManifest(
            model_id="mobilenet_v3_small",
            architecture="MobileNetV3",
            weights_source="none",
            device="cpu",
            num_classes=1000,
            total_parameters=10,
            trainable_parameters=0,
            total_bytes=40,
            dtypes=["torch.float32"],
            model_sha256="a" * 64,
        ),
        dataset_manifest=DatasetManifest(
            dataset_id="syn",
            name="syn",
            source="mem",
            split="val",
            sample_count=100,
            num_classes_in_subset=10,
            dataset_sha256="b" * 64,
        ),
        baseline_metrics=BaselineMetrics(
            num_samples=100,
            num_observed_classes=10,
            accuracy=baseline_acc,
            top5_accuracy=0.95,
            mean_cross_entropy_loss=0.5,
            non_finite_loss_count=0,
            non_finite_prediction_count=0,
            mean_latency_ms_per_sample=1.0,
            throughput_samples_per_sec=1000.0,
            wall_time_sec=0.1,
            batch_size=16,
            device="cpu",
        ),
        summary=summary,
        original_model_unchanged=intact,
    )


@pytest.mark.unit
def test_release_gate_pass_includes_non_certification_warning() -> None:
    profile = MissionProfile(
        profile_id="research-basic",
        name="Research Basic",
        intended_application="CPU classification research",
        min_baseline_accuracy=0.75,
        max_mean_degradation=0.02,
        max_failure_rate=0.05,
        max_non_finite_trials=0,
        min_completed_trials=10,
    )
    report = evaluate_release_gate(profile, _make_campaign())
    assert report.overall_outcome == "PASS"
    assert report.non_certification_warning == NON_CERTIFICATION_WARNING
    assert all(c.status == "PASS" for c in report.criteria)


@pytest.mark.unit
def test_release_gate_fail_cases_and_precedence() -> None:
    profile = MissionProfile(
        profile_id="strict",
        name="Strict",
        intended_application="Edge monitoring research",
        min_baseline_accuracy=0.75,
        max_mean_degradation=0.02,
        max_failure_rate=0.05,
        max_non_finite_trials=0,
        min_completed_trials=20,  # also insufficient
    )
    camp = _make_campaign(
        baseline_acc=0.60,  # fails baseline
        deltas=[0.1, 0.2],
        failures=[True, True],
        nf_flags=[False, True],
        intact=False,
    )
    report = evaluate_release_gate(profile, camp)
    # FAIL must take precedence over INSUFFICIENT_EVIDENCE
    assert report.overall_outcome == "FAIL"
    statuses = {c.criterion_id: c.status for c in report.criteria}
    assert statuses["evidence_min_trials"] == "INSUFFICIENT_EVIDENCE"
    assert statuses["model_immutability"] == "FAIL"
    assert statuses["min_baseline_accuracy"] == "FAIL"
    assert statuses["max_non_finite_trials"] == "FAIL"


@pytest.mark.unit
def test_release_gate_insufficient_evidence_for_small_zero_failure_sample() -> None:
    profile = MissionProfile(
        profile_id="bounded",
        name="Bounded Failure Rate",
        intended_application="Research evaluation",
        max_wilson_upper_bound=0.10,  # 0/12 gives upper bound ~0.2425 > 0.10!
        min_completed_trials=10,
    )
    report = evaluate_release_gate(profile, _make_campaign())
    assert report.overall_outcome == "INSUFFICIENT_EVIDENCE"
    bound_crit = next(c for c in report.criteria if c.criterion_id == "max_wilson_upper_bound")
    assert bound_crit.status == "INSUFFICIENT_EVIDENCE"
    assert "Too few trials" in bound_crit.explanation
