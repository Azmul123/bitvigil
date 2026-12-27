"""Benchmark comparability validation guard (WP-12.4)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from bitvigil.analysis import ComparabilityCheck, compare_campaign_runs


class BenchmarkComparabilityReport(BaseModel):
    """Strict pass/reject comparability verdict for two benchmark result bundles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_a_id: str
    run_b_id: str
    comparable: bool
    blocking_mismatches: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: list[ComparabilityCheck] = Field(default_factory=list)


def validate_benchmark_pair(run_a_dir: Path, run_b_dir: Path) -> BenchmarkComparabilityReport:
    """Validate whether two benchmark run directories may be compared side by side."""
    report = compare_campaign_runs(run_a_dir, run_b_dir)
    blocking = [
        f"{c.field}: {c.baseline_value} vs {c.candidate_value} ({c.note})"
        for c in report.checks
        if c.blocking and c.status in ("DIFF", "MISSING")
    ]
    return BenchmarkComparabilityReport(
        run_a_id=report.baseline_campaign_id,
        run_b_id=report.candidate_campaign_id,
        comparable=report.comparable,
        blocking_mismatches=blocking,
        warnings=report.warnings,
        checks=report.checks,
    )
