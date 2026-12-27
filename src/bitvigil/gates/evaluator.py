"""Deterministic Mission-Aware Release Gate evaluator (PASS / FAIL / INSUFFICIENT_EVIDENCE)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bitvigil.campaigns import CampaignResult
from bitvigil.mission.profile import MissionProfile

GateOutcome = Literal["PASS", "FAIL", "INSUFFICIENT_EVIDENCE"]

NON_CERTIFICATION_WARNING = (
    "PASS means only that the user-defined criteria were met under the tested conditions "
    "and declared evidence rules. It does NOT constitute safety certification, regulatory "
    "approval, or proof of fault-free deployment."
)


class CriterionResult(BaseModel):
    """Single criterion evaluation with observed value, uncertainty, and explanation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion_id: str
    name: str
    threshold: str
    observed: str
    uncertainty_note: str | None = None
    status: GateOutcome
    explanation: str


class ReleaseGateReport(BaseModel):
    """Traceable Release Gate decision tied to one MissionProfile and one CampaignResult."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    profile_id: str
    profile_name: str
    campaign_id: str
    overall_outcome: GateOutcome
    criteria: list[CriterionResult] = Field(default_factory=list)
    evaluated_scope: str
    excluded_scenarios: list[str] = Field(default_factory=list)
    non_certification_warning: str = NON_CERTIFICATION_WARNING


def evaluate_release_gate(
    profile: MissionProfile,
    campaign: CampaignResult,
) -> ReleaseGateReport:
    """Evaluate a CampaignResult against a user-defined MissionProfile deterministically.

    Precedence:
    - Any violated criterion with valid evidence -> overall FAIL.
    - Otherwise, any criterion lacking required evidence -> overall INSUFFICIENT_EVIDENCE.
    - Otherwise -> overall PASS (never a safety certificate).
    """
    summary = campaign.summary
    criteria: list[CriterionResult] = []

    # 1. Minimum evidence / completed trials
    if campaign.status != "completed" or summary.completed_trials < profile.min_completed_trials:
        criteria.append(
            CriterionResult(
                criterion_id="evidence_min_trials",
                name="Minimum completed trials",
                threshold=f">= {profile.min_completed_trials} (status='completed')",
                observed=f"{summary.completed_trials} (status='{campaign.status}')",
                status="INSUFFICIENT_EVIDENCE",
                explanation=(
                    "Campaign did not finish cleanly with the required minimum number of trials."
                ),
            )
        )
    else:
        criteria.append(
            CriterionResult(
                criterion_id="evidence_min_trials",
                name="Minimum completed trials",
                threshold=f">= {profile.min_completed_trials} (status='completed')",
                observed=f"{summary.completed_trials} (status='{campaign.status}')",
                status="PASS",
                explanation="Minimum trial count and clean completion satisfied.",
            )
        )

    # 2. Original model immutability
    if profile.require_model_unchanged:
        intact = campaign.original_model_unchanged
        criteria.append(
            CriterionResult(
                criterion_id="model_immutability",
                name="Original model unchanged",
                threshold="True",
                observed=str(intact),
                status="PASS" if intact else "FAIL",
                explanation=(
                    "Canonical SHA-256 matched before and after the campaign."
                    if intact
                    else "Original model integrity check failed."
                ),
            )
        )

    # 3. Minimum clean baseline accuracy
    if profile.min_baseline_accuracy is not None:
        obs_acc = campaign.baseline_metrics.accuracy
        passed = obs_acc >= profile.min_baseline_accuracy
        criteria.append(
            CriterionResult(
                criterion_id="min_baseline_accuracy",
                name="Minimum baseline accuracy",
                threshold=f">= {profile.min_baseline_accuracy:.4f}",
                observed=f"{obs_acc:.4f}",
                status="PASS" if passed else "FAIL",
                explanation=(
                    "Clean baseline meets declared threshold."
                    if passed
                    else "Clean baseline falls below declared minimum accuracy."
                ),
            )
        )

    # 4. Maximum mean accuracy degradation (B - F)
    if profile.max_mean_degradation is not None:
        mean_d = summary.accuracy_delta_stats.mean
        ci_note = (
            f"95% bootstrap CI: [{summary.accuracy_delta_stats.mean_ci_lower}, "
            f"{summary.accuracy_delta_stats.mean_ci_upper}]"
            if summary.accuracy_delta_stats.mean_ci_lower is not None
            else None
        )
        if mean_d is None:
            status: GateOutcome = "INSUFFICIENT_EVIDENCE"
            obs_str = "unavailable"
            expl = "No finite degradation observations available."
        elif mean_d <= profile.max_mean_degradation:
            status = "PASS"
            obs_str = f"{mean_d:+.6f}"
            expl = "Observed mean degradation within declared threshold."
        else:
            status = "FAIL"
            obs_str = f"{mean_d:+.6f}"
            expl = "Observed mean degradation exceeds declared maximum."
        criteria.append(
            CriterionResult(
                criterion_id="max_mean_degradation",
                name="Maximum mean accuracy degradation",
                threshold=f"<= {profile.max_mean_degradation:.4f}",
                observed=obs_str,
                uncertainty_note=ci_note,
                status=status,
                explanation=expl,
            )
        )

    # 5. Maximum observed failure rate
    if profile.max_failure_rate is not None:
        prop = summary.failure_rate.proportion
        if prop is None:
            status = "INSUFFICIENT_EVIDENCE"
            obs_str = "unavailable"
            expl = "Zero completed trials; failure rate cannot be evaluated."
        elif prop <= profile.max_failure_rate:
            status = "PASS"
            obs_str = f"{prop:.4f}"
            expl = "Observed failure rate within declared threshold."
        else:
            status = "FAIL"
            obs_str = f"{prop:.4f}"
            expl = "Observed failure rate exceeds declared maximum."
        criteria.append(
            CriterionResult(
                criterion_id="max_failure_rate",
                name="Maximum observed failure rate",
                threshold=f"<= {profile.max_failure_rate:.4f}",
                observed=obs_str,
                uncertainty_note=summary.failure_rate.note,
                status=status,
                explanation=expl,
            )
        )

    # 6. Maximum Wilson upper confidence bound
    if profile.max_wilson_upper_bound is not None:
        upper = summary.failure_rate.ci_upper
        if upper is None:
            status = "INSUFFICIENT_EVIDENCE"
            obs_str = "unavailable"
            expl = "Wilson upper bound unavailable."
        elif upper <= profile.max_wilson_upper_bound:
            status = "PASS"
            obs_str = f"{upper:.4f}"
            expl = "Wilson upper bound within declared confidence threshold."
        else:
            status = "INSUFFICIENT_EVIDENCE" if summary.failure_rate.successes == 0 else "FAIL"
            obs_str = f"{upper:.4f}"
            expl = (
                "Too few trials to bound failure rate below threshold "
                "despite zero observed failures."
                if summary.failure_rate.successes == 0
                else "Wilson upper bound exceeds declared threshold."
            )
        criteria.append(
            CriterionResult(
                criterion_id="max_wilson_upper_bound",
                name="Maximum Wilson upper bound on failure rate",
                threshold=f"<= {profile.max_wilson_upper_bound:.4f}",
                observed=obs_str,
                uncertainty_note=summary.failure_rate.note,
                status=status,
                explanation=expl,
            )
        )

    # 7. Maximum non-finite trials
    if profile.max_non_finite_trials is not None:
        nf = summary.non_finite_trial_count
        passed = nf <= profile.max_non_finite_trials
        criteria.append(
            CriterionResult(
                criterion_id="max_non_finite_trials",
                name="Maximum non-finite trials",
                threshold=f"<= {profile.max_non_finite_trials}",
                observed=str(nf),
                status="PASS" if passed else "FAIL",
                explanation=(
                    "Non-finite trial count within declared maximum."
                    if passed
                    else "Non-finite trial count exceeds declared maximum."
                ),
            )
        )

    if any(c.status == "FAIL" for c in criteria):
        overall: GateOutcome = "FAIL"
    elif any(c.status == "INSUFFICIENT_EVIDENCE" for c in criteria):
        overall = "INSUFFICIENT_EVIDENCE"
    else:
        overall = "PASS"

    scope = (
        f"model={campaign.model_manifest.model_id}, "
        f"dataset={campaign.dataset_manifest.name} "
        f"({campaign.dataset_manifest.sample_count} samples), "
        f"strategy={campaign.config.strategy}, sampling={summary.sampling_label}, "
        f"trials={summary.completed_trials}/{summary.total_trials_planned}"
    )

    return ReleaseGateReport(
        profile_id=profile.profile_id,
        profile_name=profile.name,
        campaign_id=campaign.campaign_id,
        overall_outcome=overall,
        criteria=criteria,
        evaluated_scope=scope,
        excluded_scenarios=list(profile.excluded_scenarios),
    )
