"""Comparative Protection Lab benchmark runner (clean vs. unprotected vs. protected)."""

from __future__ import annotations

import copy
import time

import torch
from torch.utils.data import DataLoader

from bitvigil.faults import FaultPlan
from bitvigil.injection import inject_fault_plan
from bitvigil.metrics import evaluate_classification_model
from bitvigil.mitigation.strategies import (
    DualOutputConsistencyMitigation,
    Mitigation,
    MitigationOverhead,
    MitigationResult,
)
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged


def compute_recovery_fraction(
    baseline: float,
    unprotected: float,
    protected: float,
) -> float | None:
    """Compute (P - U) / (B - U) when B != U; can be negative or > 1."""
    denom = baseline - unprotected
    if denom == 0.0:
        return None
    return round((protected - unprotected) / denom, 6)


def benchmark_mitigation(
    clean_model: torch.nn.Module,
    fault_plan: FaultPlan,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    strategy: Mitigation,
    *,
    device: str = "cpu",
    batch_size: int = 16,
) -> MitigationResult:
    """Compare clean baseline, unprotected faulted copy, and protected faulted copy."""
    clean_sha = compute_state_dict_sha256(clean_model.state_dict())
    strategy.prepare(clean_model)

    try:
        baseline_metrics = evaluate_classification_model(
            clean_model, dataloader, device=device, batch_size=batch_size
        )
        unprotected_model, _ = inject_fault_plan(clean_model, fault_plan, trial_id="unprotected")
        unprotected_metrics = evaluate_classification_model(
            unprotected_model, dataloader, device=device, batch_size=batch_size
        )

        # Fresh disposable clone for protected path
        protected_candidate = copy.deepcopy(unprotected_model)
        protected_model, outcome = strategy.apply_or_check(protected_candidate)

        if isinstance(strategy, DualOutputConsistencyMitigation):
            t0 = time.perf_counter()
            protected_metrics = evaluate_classification_model(
                protected_model, dataloader, device=device, batch_size=batch_size
            )
            # Second pass simulating software double-execution consistency check
            _second_pass = evaluate_classification_model(
                protected_model, dataloader, device=device, batch_size=batch_size
            )
            elapsed = max(time.perf_counter() - t0, 1e-9)
            prot_latency = (elapsed / protected_metrics.num_samples) * 1000.0
            disagreements = 1 if protected_metrics.accuracy != _second_pass.accuracy else 0
            faults_detected = disagreements
        else:
            protected_metrics = evaluate_classification_model(
                protected_model, dataloader, device=device, batch_size=batch_size
            )
            prot_latency = protected_metrics.mean_latency_ms_per_sample
            faults_detected = outcome.faults_detected

        unp_latency = unprotected_metrics.mean_latency_ms_per_sample
        latency_ratio = (
            round((prot_latency - unp_latency) / unp_latency, 6) if unp_latency > 0 else None
        )
        recovery = compute_recovery_fraction(
            baseline_metrics.accuracy,
            unprotected_metrics.accuracy,
            protected_metrics.accuracy,
        )

        rec_note = (
            f"Under this tested fault plan, '{strategy.name}' achieved "
            f"protected_acc={protected_metrics.accuracy:.4f} vs "
            f"unprotected_acc={unprotected_metrics.accuracy:.4f} "
            f"(baseline={baseline_metrics.accuracy:.4f}, recovery_fraction={recovery}). "
            "This does NOT guarantee protection against untested fault scenarios."
        )

        return MitigationResult(
            mitigation_name=strategy.name,
            baseline_accuracy=baseline_metrics.accuracy,
            unprotected_accuracy=unprotected_metrics.accuracy,
            protected_accuracy=protected_metrics.accuracy,
            recovery_fraction=recovery,
            baseline_non_finite_predictions=baseline_metrics.non_finite_prediction_count,
            unprotected_non_finite_predictions=unprotected_metrics.non_finite_prediction_count,
            protected_non_finite_predictions=protected_metrics.non_finite_prediction_count,
            faults_detected=faults_detected,
            repair_attempted=outcome.repair_attempted,
            overhead=MitigationOverhead(
                unprotected_latency_ms_per_sample=round(unp_latency, 4),
                protected_latency_ms_per_sample=round(prot_latency, 4),
                latency_overhead_ratio=latency_ratio,
                extra_memory_bytes=outcome.extra_memory_bytes,
            ),
            limitations=strategy.describe_limitations(),
            recommendation_note=rec_note,
        )
    finally:
        verify_model_unchanged(clean_model, clean_sha)
