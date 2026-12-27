"""Statistical summaries, Wilson/bootstrap CIs, and honest uncertainty reporting.

No universal reliability score is produced. Every interval states its method,
confidence level, sample count, and scope caveats.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ProportionInterval(BaseModel):
    """Binomial proportion estimate with Wilson score confidence interval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str = "wilson_score"
    successes: int
    total: int
    proportion: float | None
    ci_lower: float | None
    ci_upper: float | None
    confidence_level: float
    note: str


class ContinuousSummary(BaseModel):
    """Empirical distribution summary with optional percentile bootstrap CI for the mean."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int
    mean: float | None
    median: float | None
    std: float | None
    min: float | None
    q05: float | None
    q25: float | None
    q75: float | None
    q95: float | None
    max: float | None
    mean_ci_method: str | None = None
    mean_ci_lower: float | None = None
    mean_ci_upper: float | None = None
    confidence_level: float | None = None


class LayerVulnerabilitySummary(BaseModel):
    """Observed degradation summary for a single parameter tensor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tensor_name: str
    trial_count: int
    sampling_label: str = "sampled"
    degradation_stats: ContinuousSummary
    failure_count: int
    failure_rate: ProportionInterval
    non_finite_trial_count: int


class CampaignSummary(BaseModel):
    """Aggregate statistical summary computed strictly from raw trial rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_trials_planned: int
    completed_trials: int
    failed_trials: int
    cancelled_trials: int
    sampling_label: str
    degradation_threshold: float
    accuracy_delta_stats: ContinuousSummary
    failure_rate: ProportionInterval
    non_finite_trial_count: int
    layer_summaries: list[LayerVulnerabilitySummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _z_value(confidence_level: float) -> float:
    """Return the two-sided standard normal quantile using scipy.stats.norm."""
    from scipy.stats import norm

    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")
    return float(norm.ppf(0.5 + confidence_level / 2.0))


def wilson_score_interval(
    successes: int,
    total: int,
    *,
    confidence_level: float = 0.95,
) -> ProportionInterval:
    """Compute a Wilson score confidence interval for a binomial proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}.")
    if total == 0:
        return ProportionInterval(
            successes=0,
            total=0,
            proportion=None,
            ci_lower=None,
            ci_upper=None,
            confidence_level=confidence_level,
            note="Unavailable: 0 completed trials.",
        )

    z = _z_value(confidence_level)
    z2 = z * z
    p_hat = successes / total
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)

    if successes == 0:
        note = (
            f"0 failures observed in {total} trials; this does NOT prove zero failure risk "
            f"(upper {int(confidence_level * 100)}% Wilson bound: {upper:.4f})."
        )
    else:
        note = (
            f"{successes} failure(s) observed in {total} trials "
            f"({int(confidence_level * 100)}% Wilson interval: [{lower:.4f}, {upper:.4f}])."
        )

    return ProportionInterval(
        successes=successes,
        total=total,
        proportion=round(p_hat, 6),
        ci_lower=round(lower, 6),
        ci_upper=round(upper, 6),
        confidence_level=confidence_level,
        note=note,
    )


def summarize_continuous(
    values: Sequence[float],
    *,
    confidence_level: float = 0.95,
    bootstrap_resamples: int = 1000,
    seed: int = 0,
) -> ContinuousSummary:
    """Summarize finite continuous observations with a percentile bootstrap CI for the mean."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    clean = [float(v) for v in values if math.isfinite(v)]
    if not clean:
        return ContinuousSummary(
            count=0,
            mean=None,
            median=None,
            std=None,
            min=None,
            q05=None,
            q25=None,
            q75=None,
            q95=None,
            max=None,
        )

    arr = np.asarray(clean, dtype=np.float64)
    count = int(arr.size)
    std_val = float(np.std(arr, ddof=1)) if count >= 2 else 0.0
    qs = np.quantile(arr, [0.05, 0.25, 0.5, 0.75, 0.95])

    ci_method: str | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    ci_conf: float | None = None

    if count >= 2 and bootstrap_resamples > 0:
        if float(np.min(arr)) == float(np.max(arr)):
            val = round(float(arr[0]), 6)
            ci_method = "degenerate_constant"
            ci_lower = val
            ci_upper = val
            ci_conf = confidence_level
        else:
            rng = np.random.default_rng(seed)
            indices = rng.integers(0, count, size=(bootstrap_resamples, count))
            boot_means = arr[indices].mean(axis=1)
            alpha = 1.0 - confidence_level
            low, high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
            ci_method = f"percentile_bootstrap_{bootstrap_resamples}"
            ci_lower = round(float(low), 6)
            ci_upper = round(float(high), 6)
            ci_conf = confidence_level

    return ContinuousSummary(
        count=count,
        mean=round(float(np.mean(arr)), 6),
        median=round(float(qs[2]), 6),
        std=round(std_val, 6),
        min=round(float(np.min(arr)), 6),
        q05=round(float(qs[0]), 6),
        q25=round(float(qs[1]), 6),
        q75=round(float(qs[3]), 6),
        q95=round(float(qs[4]), 6),
        max=round(float(np.max(arr)), 6),
        mean_ci_method=ci_method,
        mean_ci_lower=ci_lower,
        mean_ci_upper=ci_upper,
        confidence_level=ci_conf,
    )


def summarize_campaign_trials(
    *,
    total_trials_planned: int,
    completed_deltas: Sequence[float],
    completed_failures: Sequence[bool],
    completed_non_finite_flags: Sequence[bool],
    per_tensor_records: Sequence[tuple[str, float, bool, bool]],
    failed_trials: int,
    cancelled_trials: int,
    sampling_label: str,
    degradation_threshold: float,
    confidence_level: float = 0.95,
    bootstrap_resamples: int = 1000,
    seed: int = 0,
    multi_value_attribution: bool = False,
) -> CampaignSummary:
    """Compute overall and per-tensor statistical summaries from raw trial records."""
    completed_count = len(completed_deltas)
    failure_count = sum(1 for f in completed_failures if f)
    non_finite_count = sum(1 for nf in completed_non_finite_flags if nf)

    overall_stats = summarize_continuous(
        completed_deltas,
        confidence_level=confidence_level,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    overall_rate = wilson_score_interval(
        failure_count,
        completed_count,
        confidence_level=confidence_level,
    )

    grouped: dict[str, list[tuple[float, bool, bool]]] = defaultdict(list)
    for tensor_name, delta, is_fail, is_nf in per_tensor_records:
        grouped[tensor_name].append((delta, is_fail, is_nf))

    layer_summaries: list[LayerVulnerabilitySummary] = []
    for idx, tensor_name in enumerate(sorted(grouped.keys())):
        items = grouped[tensor_name]
        deltas = [x[0] for x in items]
        fails = sum(1 for x in items if x[1])
        nfs = sum(1 for x in items if x[2])
        layer_summaries.append(
            LayerVulnerabilitySummary(
                tensor_name=tensor_name,
                trial_count=len(items),
                sampling_label=sampling_label,
                degradation_stats=summarize_continuous(
                    deltas,
                    confidence_level=confidence_level,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed + idx + 1,
                ),
                failure_count=fails,
                failure_rate=wilson_score_interval(
                    fails,
                    len(items),
                    confidence_level=confidence_level,
                ),
                non_finite_trial_count=nfs,
            )
        )

    layer_summaries.sort(
        key=lambda s: (
            -(s.degradation_stats.mean if s.degradation_stats.mean is not None else -1e9),
            s.tensor_name,
        )
    )

    warnings: list[str] = [
        "Software-simulated parameter faults only; does not represent physical hardware faults."
    ]
    if sampling_label == "sampled":
        warnings.append(
            "Sampled campaign only; untested parameters and bit positions are NOT guaranteed safe."
        )
    if completed_count > 0 and failure_count == 0:
        warnings.append(overall_rate.note)
    if len(layer_summaries) > 1:
        warnings.append(
            f"Multiple-comparison caveat: ranking {len(layer_summaries)} layers/tensors "
            "from finite sampled trials can reflect sampling noise; confirm findings on "
            "held-out seeds or data."
        )
    if multi_value_attribution:
        warnings.append(
            "Multi-tensor attribution caveat: when values_per_trial > 1, the full trial "
            "accuracy delta is recorded against every touched tensor equally; this does "
            "not isolate individual tensor causation."
        )
    if non_finite_count > 0:
        warnings.append(
            f"{non_finite_count} completed trial(s) produced non-finite predictions or loss."
        )
    if failed_trials > 0 or cancelled_trials > 0:
        warnings.append(
            f"Incomplete campaign: {failed_trials} failed, {cancelled_trials} cancelled "
            f"out of {total_trials_planned} planned trials."
        )

    return CampaignSummary(
        total_trials_planned=total_trials_planned,
        completed_trials=completed_count,
        failed_trials=failed_trials,
        cancelled_trials=cancelled_trials,
        sampling_label=sampling_label,
        degradation_threshold=degradation_threshold,
        accuracy_delta_stats=overall_stats,
        failure_rate=overall_rate,
        non_finite_trial_count=non_finite_count,
        layer_summaries=layer_summaries,
        warnings=warnings,
    )
