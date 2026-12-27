"""Unit tests for Wilson intervals, bootstrap CIs, and campaign summaries."""

from __future__ import annotations

import pytest

from bitvigil.statistics import (
    summarize_campaign_trials,
    summarize_continuous,
    wilson_score_interval,
)


@pytest.mark.unit
def test_wilson_score_interval_zero_failures_wording_and_bounds() -> None:
    res = wilson_score_interval(0, 10, confidence_level=0.95)
    assert res.proportion == 0.0
    assert res.ci_lower == 0.0
    # Exact analytical 95% Wilson upper bound for 0/10 is z^2 / (n + z^2) ~= 0.2775
    assert res.ci_upper == pytest.approx(0.277533, abs=1e-4)
    assert "does NOT prove zero failure risk" in res.note

    empty = wilson_score_interval(0, 0)
    assert empty.proportion is None
    assert "Unavailable" in empty.note


@pytest.mark.unit
def test_wilson_score_interval_known_values_and_validation() -> None:
    half = wilson_score_interval(5, 10, confidence_level=0.95)
    assert half.proportion == 0.5
    assert half.ci_lower == pytest.approx(0.236593, abs=1e-4)
    assert half.ci_upper == pytest.approx(0.763407, abs=1e-4)

    all_fail = wilson_score_interval(10, 10, confidence_level=0.95)
    assert all_fail.proportion == 1.0
    assert all_fail.ci_upper == 1.0

    with pytest.raises(ValueError, match="Invalid binomial counts"):
        wilson_score_interval(11, 10)


@pytest.mark.unit
def test_summarize_continuous_bootstrap_determinism_and_edge_cases() -> None:
    empty = summarize_continuous([])
    assert empty.count == 0
    assert empty.mean is None

    constant = summarize_continuous([0.2, 0.2, 0.2, 0.2], confidence_level=0.95)
    assert constant.mean == 0.2
    assert constant.std == 0.0
    assert constant.mean_ci_method == "degenerate_constant"
    assert constant.mean_ci_lower == 0.2
    assert constant.mean_ci_upper == 0.2

    vals = [0.0, 0.1, 0.2, 0.5, 0.8]
    s1 = summarize_continuous(vals, bootstrap_resamples=500, seed=7)
    s2 = summarize_continuous(vals, bootstrap_resamples=500, seed=7)
    assert s1 == s2
    assert s1.mean == pytest.approx(0.32, abs=1e-6)
    assert s1.mean_ci_lower is not None and s1.mean_ci_upper is not None
    assert s1.mean_ci_lower <= s1.mean <= s1.mean_ci_upper


@pytest.mark.unit
def test_summarize_campaign_trials_includes_caveats_and_layer_ranking() -> None:
    summary = summarize_campaign_trials(
        total_trials_planned=4,
        completed_deltas=[0.0, 0.0, 0.2, 0.4],
        completed_failures=[False, False, True, True],
        completed_non_finite_flags=[False, False, False, True],
        per_tensor_records=[
            ("layer_a", 0.0, False, False),
            ("layer_a", 0.0, False, False),
            ("layer_b", 0.2, True, False),
            ("layer_b", 0.4, True, True),
        ],
        failed_trials=0,
        cancelled_trials=0,
        sampling_label="sampled",
        degradation_threshold=0.05,
        bootstrap_resamples=300,
        seed=42,
    )
    assert summary.completed_trials == 4
    assert summary.failure_rate.successes == 2
    assert summary.non_finite_trial_count == 1
    assert summary.layer_summaries[0].tensor_name == "layer_b"
    assert summary.layer_summaries[1].tensor_name == "layer_a"
    joined = " ".join(summary.warnings)
    assert "Multiple-comparison caveat" in joined
    assert "Sampled campaign only" in joined
    assert "non-finite" in joined
