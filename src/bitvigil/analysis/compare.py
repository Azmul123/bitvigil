"""Model-version reliability regression and historical campaign comparison (WP-12.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bitvigil.storage import verify_run_manifest

CheckStatus = Literal["MATCH", "DIFF", "WARN", "MISSING"]
RegressionVerdict = Literal["IMPROVED", "UNCHANGED", "REGRESSED", "INCOMPARABLE"]


class ComparabilityCheck(BaseModel):
    """Single comparability invariant checked between two campaign runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    status: CheckStatus
    blocking: bool
    baseline_value: str
    candidate_value: str
    note: str


class MetricDelta(BaseModel):
    """Directional delta between baseline (A) and candidate (B) campaign metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_accuracy_a: float | None
    baseline_accuracy_b: float | None
    baseline_accuracy_delta: float | None  # B - A (positive is better)
    mean_degradation_a: float | None
    mean_degradation_b: float | None
    mean_degradation_delta: float | None  # B - A (positive is worse)
    failure_rate_a: float | None
    failure_rate_b: float | None
    failure_rate_delta: float | None  # B - A (positive is worse)
    wilson_upper_a: float | None
    wilson_upper_b: float | None
    non_finite_trials_a: int
    non_finite_trials_b: int
    non_finite_trials_delta: int  # B - A (positive is worse)


class CampaignComparisonReport(BaseModel):
    """Structured reliability regression report comparing two saved campaigns."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    baseline_campaign_id: str
    candidate_campaign_id: str
    comparison_kind: Literal["same_model_replay", "model_version_comparison"]
    comparable: bool
    verdict: RegressionVerdict
    checks: list[ComparabilityCheck] = Field(default_factory=list)
    deltas: MetricDelta
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def load_run_metadata(run_dir: Path, *, verify_integrity: bool = True) -> dict[str, Any]:
    """Load required JSON metadata files after verifying `manifest.sha256`."""
    required = (
        "config.json",
        "environment.json",
        "model_manifest.json",
        "dataset_manifest.json",
        "baseline.json",
        "summary.json",
    )
    if verify_integrity:
        verify_run_manifest(run_dir, required_files=required)
    loaded: dict[str, Any] = {}
    for name in required:
        path = run_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required campaign file: {name}")
        loaded[name.removesuffix(".json")] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _compare_field(
    field: str,
    val_a: Any,
    val_b: Any,
    *,
    blocking: bool,
    note_match: str = "Matches.",
    note_diff: str = "Mismatch detected.",
) -> ComparabilityCheck:
    if val_a is None or val_b is None:
        return ComparabilityCheck(
            field=field,
            status="MISSING",
            blocking=blocking,
            baseline_value=str(val_a),
            candidate_value=str(val_b),
            note="Metadata missing from one or both runs.",
        )
    if val_a == val_b:
        return ComparabilityCheck(
            field=field,
            status="MATCH",
            blocking=blocking,
            baseline_value=str(val_a),
            candidate_value=str(val_b),
            note=note_match,
        )
    return ComparabilityCheck(
        field=field,
        status="DIFF" if blocking else "WARN",
        blocking=blocking,
        baseline_value=str(val_a),
        candidate_value=str(val_b),
        note=note_diff,
    )


def _sub(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(b - a, 6)


def compare_campaign_runs(
    baseline_run_dir: Path,
    candidate_run_dir: Path,
    *,
    tolerance: float = 1e-6,
) -> CampaignComparisonReport:
    """Compare two saved campaign runs and enforce strict comparability invariants."""
    run_a = load_run_metadata(baseline_run_dir)
    run_b = load_run_metadata(candidate_run_dir)

    cfg_a, cfg_b = run_a["config"], run_b["config"]
    dm_a, dm_b = run_a["dataset_manifest"], run_b["dataset_manifest"]
    mm_a, mm_b = run_a["model_manifest"], run_b["model_manifest"]
    env_a, env_b = run_a["environment"], run_b["environment"]
    sm_a, sm_b = run_a["summary"]["summary"], run_b["summary"]["summary"]
    bl_a, bl_b = run_a["baseline"], run_b["baseline"]

    checks: list[ComparabilityCheck] = [
        _compare_field(
            "dataset_sha256",
            dm_a.get("dataset_sha256"),
            dm_b.get("dataset_sha256"),
            blocking=True,
            note_diff="Different datasets cannot be directly compared.",
        ),
        _compare_field(
            "preprocessing",
            dm_a.get("preprocessing"),
            dm_b.get("preprocessing"),
            blocking=True,
            note_diff="Different preprocessing pipelines invalidate direct comparison.",
        ),
        _compare_field(
            "fault_mechanism",
            run_a["summary"].get("fault_mechanism"),
            run_b["summary"].get("fault_mechanism"),
            blocking=True,
            note_diff="Cannot mix different fault mechanisms (e.g., parameter vs activation).",
        ),
        _compare_field(
            "strategy",
            cfg_a.get("strategy"),
            cfg_b.get("strategy"),
            blocking=True,
            note_diff="Different sampling strategies produce incomparable estimates.",
        ),
        _compare_field(
            "target_tensors",
            (
                sorted(dict.fromkeys(cfg_a["target_tensors"]))
                if cfg_a.get("target_tensors") is not None
                else None
            ),
            (
                sorted(dict.fromkeys(cfg_b["target_tensors"]))
                if cfg_b.get("target_tensors") is not None
                else None
            ),
            blocking=(
                cfg_a.get("strategy") in ("layer_restricted", "stratified_by_layer")
                or cfg_b.get("strategy") in ("layer_restricted", "stratified_by_layer")
                or cfg_a.get("target_tensors") is not None
                or cfg_b.get("target_tensors") is not None
            ),
            note_diff="Different target_tensors restrict campaigns to different layers.",
        ),
        _compare_field(
            "values_per_trial",
            cfg_a.get("values_per_trial"),
            cfg_b.get("values_per_trial"),
            blocking=True,
            note_diff="Different fault budgets (values_per_trial).",
        ),
        _compare_field(
            "bits_per_value",
            cfg_a.get("bits_per_value"),
            cfg_b.get("bits_per_value"),
            blocking=True,
            note_diff="Different fault budgets (bits_per_value).",
        ),
        _compare_field(
            "bit_field",
            cfg_a.get("bit_field"),
            cfg_b.get("bit_field"),
            blocking=True,
            note_diff="Different bit-field restrictions.",
        ),
        _compare_field(
            "degradation_threshold",
            cfg_a.get("degradation_threshold"),
            cfg_b.get("degradation_threshold"),
            blocking=True,
            note_diff="Different failure definitions (degradation_threshold).",
        ),
        _compare_field(
            "confidence_level",
            cfg_a.get("confidence_level"),
            cfg_b.get("confidence_level"),
            blocking=True,
            note_diff="Different statistical confidence levels.",
        ),
        # Non-blocking environment & sample-size checks
        _compare_field(
            "num_trials",
            sm_a.get("completed_trials"),
            sm_b.get("completed_trials"),
            blocking=False,
            note_diff="Different completed trial counts affect interval widths.",
        ),
        _compare_field(
            "device",
            bl_a.get("device"),
            bl_b.get("device"),
            blocking=False,
            note_diff=(
                "Different devices (CPU vs GPU) can shift timing and floating-point behavior."
            ),
        ),
        _compare_field(
            "os_machine",
            f"{env_a.get('os_name')}/{env_a.get('machine')}",
            f"{env_b.get('os_name')}/{env_b.get('machine')}",
            blocking=False,
            note_diff="Different host OS/architecture.",
        ),
        _compare_field(
            "bitvigil_version",
            env_a.get("bitvigil_version"),
            env_b.get("bitvigil_version"),
            blocking=False,
            note_diff="Different BitVigil versions.",
        ),
    ]

    same_model = mm_a.get("model_sha256") == mm_b.get("model_sha256")
    kind: Literal["same_model_replay", "model_version_comparison"] = (
        "same_model_replay" if same_model else "model_version_comparison"
    )

    blocking_failures = [c for c in checks if c.blocking and c.status in ("DIFF", "MISSING")]
    warnings = [f"{c.field}: {c.note}" for c in checks if not c.blocking and c.status != "MATCH"]
    warnings.append(
        "Comparison reflects software-simulated parameter/campaign data only; "
        "not physical hardware testing or safety certification."
    )

    acc_a = bl_a.get("accuracy")
    acc_b = bl_b.get("accuracy")
    md_a = sm_a.get("accuracy_delta_stats", {}).get("mean")
    md_b = sm_b.get("accuracy_delta_stats", {}).get("mean")
    fr_a = sm_a.get("failure_rate", {}).get("proportion")
    fr_b = sm_b.get("failure_rate", {}).get("proportion")
    wl_a = sm_a.get("failure_rate", {}).get("ci_lower")
    wl_b = sm_b.get("failure_rate", {}).get("ci_lower")
    wu_a = sm_a.get("failure_rate", {}).get("ci_upper")
    wu_b = sm_b.get("failure_rate", {}).get("ci_upper")
    nf_a = int(sm_a.get("non_finite_trial_count", 0))
    nf_b = int(sm_b.get("non_finite_trial_count", 0))

    deltas = MetricDelta(
        baseline_accuracy_a=acc_a,
        baseline_accuracy_b=acc_b,
        baseline_accuracy_delta=_sub(acc_a, acc_b),
        mean_degradation_a=md_a,
        mean_degradation_b=md_b,
        mean_degradation_delta=_sub(md_a, md_b),
        failure_rate_a=fr_a,
        failure_rate_b=fr_b,
        failure_rate_delta=_sub(fr_a, fr_b),
        wilson_upper_a=wu_a,
        wilson_upper_b=wu_b,
        non_finite_trials_a=nf_a,
        non_finite_trials_b=nf_b,
        non_finite_trials_delta=nf_b - nf_a,
    )

    reasons: list[str] = []
    if blocking_failures:
        verdict: RegressionVerdict = "INCOMPARABLE"
        for chk in blocking_failures:
            reasons.append(f"Blocking mismatch on '{chk.field}': {chk.note}")
    else:
        regressed = False
        improved = False
        if deltas.baseline_accuracy_delta is not None:
            if deltas.baseline_accuracy_delta < -tolerance:
                regressed = True
                reasons.append(
                    f"Baseline accuracy dropped ({deltas.baseline_accuracy_delta:+.4f})."
                )
            elif deltas.baseline_accuracy_delta > tolerance:
                improved = True
                reasons.append(
                    f"Baseline accuracy improved ({deltas.baseline_accuracy_delta:+.4f})."
                )
        if deltas.mean_degradation_delta is not None:
            if deltas.mean_degradation_delta > tolerance:
                regressed = True
                reasons.append(
                    f"Mean fault degradation increased ({deltas.mean_degradation_delta:+.4f})."
                )
            elif deltas.mean_degradation_delta < -tolerance:
                improved = True
                reasons.append(
                    f"Mean fault degradation decreased ({deltas.mean_degradation_delta:+.4f})."
                )
        if deltas.failure_rate_delta is not None:
            if deltas.failure_rate_delta > tolerance:
                regressed = True
                reasons.append(f"Failure rate increased ({deltas.failure_rate_delta:+.4f}).")
            elif deltas.failure_rate_delta < -tolerance:
                improved = True
                reasons.append(f"Failure rate decreased ({deltas.failure_rate_delta:+.4f}).")
        if deltas.non_finite_trials_delta > 0:
            regressed = True
            reasons.append(f"Non-finite trial count increased (+{deltas.non_finite_trials_delta}).")
        elif deltas.non_finite_trials_delta < 0:
            improved = True
            reasons.append(f"Non-finite trial count decreased ({deltas.non_finite_trials_delta}).")

        if regressed:
            verdict = "REGRESSED"
        elif improved:
            verdict = "IMPROVED"
        else:
            verdict = "UNCHANGED"
            reasons.append("All comparable reliability metrics match within tolerance.")

        if (
            verdict in ("IMPROVED", "REGRESSED")
            and wl_a is not None
            and wu_a is not None
            and wl_b is not None
            and wu_b is not None
            and max(float(wl_a), float(wl_b)) <= min(float(wu_a), float(wu_b))
        ):
            warnings.append(
                f"Uncertainty overlap: Wilson failure-rate intervals overlap "
                f"([{wl_a:.4f}, {wu_a:.4f}] vs [{wl_b:.4f}, {wu_b:.4f}]); "
                "point-estimate differences may reflect finite sampling noise."
            )

    return CampaignComparisonReport(
        baseline_campaign_id=str(run_a["summary"].get("campaign_id", baseline_run_dir.name)),
        candidate_campaign_id=str(run_b["summary"].get("campaign_id", candidate_run_dir.name)),
        comparison_kind=kind,
        comparable=len(blocking_failures) == 0,
        verdict=verdict,
        checks=checks,
        deltas=deltas,
        reasons=reasons,
        warnings=warnings,
    )
