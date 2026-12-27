"""Held-out selective parameter protection evaluation (WP-12.6).

Enforces strict separation between discovery and held-out validation:
1. A discovery campaign (seed S1, discovery dataloader) ranks FP32 parameter tensors.
2. Top-K tensors are selected strictly from discovery-phase outcomes.
3. An independent held-out campaign (seed S2 != S1, held-out dataloader) compares
   unprotected vs. selective top-K checkpoint rollback vs. full-model rollback.

Every result is labeled as software-simulated parameter faults only and never claims
universal fault tolerance or guaranteed recovery.
"""

from __future__ import annotations

import copy
import hashlib
import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch.utils.data import DataLoader

from bitvigil.faults.models import (
    FAULT_MECHANISM_PARAM,
    BitFieldFilter,
    RandomBitFlipFaultModel,
)
from bitvigil.injection import get_eligible_fp32_parameters, inject_fault_plan
from bitvigil.metrics import evaluate_classification_model
from bitvigil.mitigation.benchmark import compute_recovery_fraction
from bitvigil.mitigation.strategies import (
    CheckpointRollbackMitigation,
    Mitigation,
    MitigationOutcome,
)
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged
from bitvigil.provenance import EnvironmentReport, capture_environment
from bitvigil.statistics import ProportionInterval, wilson_score_interval


def _tensor_sha256(tensor: torch.Tensor) -> str:
    cpu_t = tensor.detach().cpu().contiguous()
    hasher = hashlib.sha256()
    hasher.update(f"{tuple(cpu_t.shape)}|{cpu_t.dtype}|".encode())
    # View raw bytes via uint8 so bfloat16/float32/int32 payloads (including sNaN) hash identically.
    hasher.update(cpu_t.view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


def _state_nbytes(state_dict: dict[str, torch.Tensor]) -> int:
    return sum(int(t.numel() * t.element_size()) for t in state_dict.values())


class SelectiveCheckpointMitigation(Mitigation):
    """Stores clean CPU backups and SHA-256 hashes ONLY for an explicit tensor subset."""

    name = "selective_checkpoint_rollback"

    def __init__(self, protected_tensors: Sequence[str]) -> None:
        unique = list(dict.fromkeys(protected_tensors))
        if not unique:
            raise ValueError("protected_tensors must contain at least one tensor name.")
        self.protected_tensors: tuple[str, ...] = tuple(unique)
        self._snapshots: dict[str, torch.Tensor] | None = None
        self._digests: dict[str, str] | None = None
        self._snapshot_bytes: int = 0

    def prepare(self, clean_model: torch.nn.Module) -> None:
        state = clean_model.state_dict()
        missing = [name for name in self.protected_tensors if name not in state]
        if missing:
            raise ValueError(f"Protected tensor(s) not found in model state_dict: {missing}.")
        self._snapshots = {
            name: state[name].detach().cpu().clone() for name in self.protected_tensors
        }
        self._digests = {name: _tensor_sha256(t) for name, t in self._snapshots.items()}
        self._snapshot_bytes = _state_nbytes(self._snapshots)

    def apply_or_check(
        self, candidate_model: torch.nn.Module
    ) -> tuple[torch.nn.Module, MitigationOutcome]:
        if self._snapshots is None or self._digests is None:
            raise RuntimeError("prepare() must be called before apply_or_check().")
        candidate_state = candidate_model.state_dict()
        corrupted: list[str] = []
        for name in self.protected_tensors:
            if name not in candidate_state:
                raise RuntimeError(f"Candidate model is missing protected tensor '{name}'.")
            if _tensor_sha256(candidate_state[name]) != self._digests[name]:
                corrupted.append(name)

        if corrupted:
            restored = copy.deepcopy(candidate_model)
            restored_state = restored.state_dict()
            with torch.no_grad():
                for name in corrupted:
                    restored_state[name].copy_(
                        self._snapshots[name].to(device=restored_state[name].device)
                    )
            after_sha = compute_state_dict_sha256(restored.state_dict())
            return restored, MitigationOutcome(
                mitigation_name=self.name,
                faults_detected=len(corrupted),
                repair_attempted=True,
                model_sha256_after=after_sha,
                extra_memory_bytes=self._snapshot_bytes,
                notes=[f"Restored {len(corrupted)} corrupted protected tensor(s): {corrupted}."],
            )

        actual_sha = compute_state_dict_sha256(candidate_state)
        return candidate_model, MitigationOutcome(
            mitigation_name=self.name,
            faults_detected=0,
            repair_attempted=False,
            model_sha256_after=actual_sha,
            extra_memory_bytes=self._snapshot_bytes,
            notes=[
                "All protected tensors match reference hashes; unprotected tensors not checked."
            ],
        )

    def describe_limitations(self) -> list[str]:
        return [
            "Detects and repairs ONLY tensors in the explicitly protected subset.",
            "Faults in unprotected tensors are NOT detected or repaired.",
            "Does not protect against transient activation or runtime computation faults.",
            "Selecting top-K tensors from finite discovery trials does not guarantee optimal "
            "coverage under shifted or unseen fault distributions.",
        ]


class HeldOutSelectiveProtectionConfig(BaseModel):
    """Configuration enforcing separate discovery and held-out seeds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str = "selective-protection-eval"
    discovery_seed: int = Field(ge=0)
    heldout_seed: int = Field(ge=0)
    discovery_trials: int = Field(default=12, ge=2, le=500)
    heldout_trials: int = Field(default=12, ge=2, le=500)
    top_k: int = Field(default=2, ge=1)
    bits_per_value: int = Field(default=1, ge=1, le=32)
    bit_field: BitFieldFilter = "exponent"
    degradation_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    batch_size: int = Field(default=16, ge=1)

    @model_validator(mode="after")
    def _prevent_seed_leakage(self) -> HeldOutSelectiveProtectionConfig:
        if self.discovery_seed == self.heldout_seed:
            raise ValueError(
                "Data leakage prevented: discovery_seed and heldout_seed must be distinct."
            )
        return self


class DiscoveryTensorRanking(BaseModel):
    """Discovery-phase vulnerability rank for one FP32 parameter tensor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tensor_name: str
    trial_count: int
    mean_degradation: float
    failure_count: int
    non_finite_trial_count: int
    selected_for_protection: bool


class HeldOutProtectionTrialRecord(BaseModel):
    """Per-trial held-out comparison across unprotected, selective, and full protection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_index: int
    seed: int
    target_tensor: str
    target_in_protected_set: bool
    bit_indices: list[int]
    baseline_accuracy: float
    unprotected_accuracy: float
    selective_accuracy: float
    full_accuracy: float
    unprotected_non_finite_preds: int
    selective_non_finite_preds: int
    full_non_finite_preds: int
    selective_faults_detected: int
    full_faults_detected: int
    selective_recovery_fraction: float | None
    full_recovery_fraction: float | None
    unprotected_is_failure: bool
    selective_is_failure: bool
    full_is_failure: bool


class HeldOutSelectiveProtectionReport(BaseModel):
    """Complete provenance-backed discovery-vs-held-out selective protection report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    experiment_id: str
    fault_mechanism: str = FAULT_MECHANISM_PARAM
    selection_basis: str = "discovery_phase_only"
    model_id: str
    model_sha256: str
    original_model_unchanged: bool
    environment: EnvironmentReport
    config: HeldOutSelectiveProtectionConfig
    protected_tensors: list[str]
    total_eligible_fp32_tensors: int
    selective_memory_bytes: int
    full_model_memory_bytes: int
    memory_savings_ratio: float
    baseline_accuracy_discovery: float
    baseline_accuracy_heldout: float
    discovery_ranking: list[DiscoveryTensorRanking]
    heldout_trials: list[HeldOutProtectionTrialRecord]
    heldout_hit_count: int
    unprotected_failure_rate: ProportionInterval
    selective_failure_rate: ProportionInterval
    full_failure_rate: ProportionInterval
    mean_unprotected_latency_ms: float
    mean_selective_latency_ms: float
    mean_full_latency_ms: float
    wall_time_sec: float
    warnings: list[str] = Field(default_factory=list)


def _spawn_seeds(base_seed: int, count: int) -> list[int]:
    seq = np.random.SeedSequence(base_seed)
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in seq.spawn(count)]


def _pick_tensor_for_trial(eligible_names: list[str], seed: int) -> str:
    rng = np.random.default_rng(seed)
    return eligible_names[int(rng.integers(0, len(eligible_names)))]


def run_heldout_selective_protection(
    clean_model: torch.nn.Module,
    discovery_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    heldout_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    config: HeldOutSelectiveProtectionConfig,
    *,
    model_id: str = "model",
    device: str = "cpu",
    same_dataloader_warning: bool = False,
) -> HeldOutSelectiveProtectionReport:
    """Run leak-free discovery-phase ranking followed by independent held-out evaluation."""
    t0 = time.perf_counter()
    clean_sha = compute_state_dict_sha256(clean_model.state_dict())
    eligible_map = get_eligible_fp32_parameters(clean_model)
    eligible_names = sorted(eligible_map.keys())
    if not eligible_names:
        raise ValueError("Model has no eligible torch.float32 parameters.")
    if config.top_k > len(eligible_names):
        raise ValueError(
            f"top_k ({config.top_k}) exceeds eligible FP32 tensor count ({len(eligible_names)})."
        )

    try:
        # ---- Phase 1: Discovery (strictly isolated from held-out seed & loader) ----
        discovery_base = evaluate_classification_model(
            clean_model, discovery_loader, device=device, batch_size=config.batch_size
        )
        disc_seeds = _spawn_seeds(config.discovery_seed, config.discovery_trials)
        disc_stats: dict[str, list[tuple[float, bool, bool]]] = defaultdict(list)

        for idx, t_seed in enumerate(disc_seeds):
            # Round-robin across tensors ensures broad discovery coverage before ranking.
            target_name = eligible_names[idx % len(eligible_names)]
            fault_model = RandomBitFlipFaultModel(
                seed=t_seed,
                num_values=1,
                bits_per_value=config.bits_per_value,
                target_tensors=[target_name],
                bit_field=config.bit_field,
            )
            plan = fault_model.generate_fault_plan(
                clean_model,
                model_id=model_id,
                model_sha256=clean_sha,
                plan_id=f"disc-{idx}",
            )
            clone_m, _ = inject_fault_plan(clean_model, plan, trial_id=f"disc-{idx}")
            metrics = evaluate_classification_model(
                clone_m, discovery_loader, device=device, batch_size=config.batch_size
            )
            degradation = discovery_base.accuracy - metrics.accuracy
            is_nf = metrics.non_finite_prediction_count > 0 or metrics.non_finite_loss_count > 0
            is_fail = degradation >= config.degradation_threshold or is_nf
            disc_stats[target_name].append((degradation, is_fail, is_nf))

        # Rank strictly from discovery records; deterministic tie-break on tensor_name.
        ranked_entries: list[tuple[str, int, float, int, int]] = []
        for name in eligible_names:
            rows = disc_stats.get(name, [])
            if rows:
                mean_deg = float(np.mean([r[0] for r in rows]))
                fail_cnt = sum(1 for r in rows if r[1])
                nf_cnt = sum(1 for r in rows if r[2])
            else:
                mean_deg = -1.0
                fail_cnt = 0
                nf_cnt = 0
            ranked_entries.append((name, len(rows), round(mean_deg, 6), fail_cnt, nf_cnt))

        ranked_entries.sort(key=lambda item: (-item[2], -item[3], -item[4], item[0]))
        protected_tensors = [item[0] for item in ranked_entries[: config.top_k]]
        protected_set = set(protected_tensors)
        discovery_ranking = [
            DiscoveryTensorRanking(
                tensor_name=name,
                trial_count=cnt,
                mean_degradation=mean_deg,
                failure_count=fail_cnt,
                non_finite_trial_count=nf_cnt,
                selected_for_protection=name in protected_set,
            )
            for name, cnt, mean_deg, fail_cnt, nf_cnt in ranked_entries
        ]

        # ---- Phase 2: Held-out validation (independent seed & loader) ----
        heldout_base = evaluate_classification_model(
            clean_model, heldout_loader, device=device, batch_size=config.batch_size
        )
        selective_strategy = SelectiveCheckpointMitigation(protected_tensors)
        full_strategy = CheckpointRollbackMitigation()
        selective_strategy.prepare(clean_model)
        full_strategy.prepare(clean_model)

        full_mem = _state_nbytes(clean_model.state_dict())
        sel_mem = selective_strategy._snapshot_bytes
        savings_ratio = round(1.0 - (sel_mem / full_mem), 6) if full_mem > 0 else 0.0

        held_seeds = _spawn_seeds(config.heldout_seed, config.heldout_trials)
        held_records: list[HeldOutProtectionTrialRecord] = []
        unp_latencies: list[float] = []
        sel_latencies: list[float] = []
        full_latencies: list[float] = []
        held_hits = 0

        for idx, t_seed in enumerate(held_seeds):
            target_name = _pick_tensor_for_trial(eligible_names, t_seed)
            in_protected = target_name in protected_set
            if in_protected:
                held_hits += 1

            fault_model = RandomBitFlipFaultModel(
                seed=t_seed,
                num_values=1,
                bits_per_value=config.bits_per_value,
                target_tensors=[target_name],
                bit_field=config.bit_field,
            )
            plan = fault_model.generate_fault_plan(
                clean_model,
                model_id=model_id,
                model_sha256=clean_sha,
                plan_id=f"held-{idx}",
            )
            bit_indices = [b for target in plan.targets for b in target.bit_indices]

            unp_model, _ = inject_fault_plan(clean_model, plan, trial_id=f"held-unp-{idx}")
            unp_metrics = evaluate_classification_model(
                unp_model, heldout_loader, device=device, batch_size=config.batch_size
            )
            unp_latencies.append(unp_metrics.mean_latency_ms_per_sample)

            sel_cand = copy.deepcopy(unp_model)
            t_sel0 = time.perf_counter()
            sel_model, sel_outcome = selective_strategy.apply_or_check(sel_cand)
            sel_metrics = evaluate_classification_model(
                sel_model, heldout_loader, device=device, batch_size=config.batch_size
            )
            sel_elapsed_ms = (
                (time.perf_counter() - t_sel0) / max(sel_metrics.num_samples, 1)
            ) * 1000.0
            sel_latencies.append(sel_elapsed_ms)

            full_cand = copy.deepcopy(unp_model)
            t_full0 = time.perf_counter()
            full_model, full_outcome = full_strategy.apply_or_check(full_cand)
            full_metrics = evaluate_classification_model(
                full_model, heldout_loader, device=device, batch_size=config.batch_size
            )
            full_elapsed_ms = (
                (time.perf_counter() - t_full0) / max(full_metrics.num_samples, 1)
            ) * 1000.0
            full_latencies.append(full_elapsed_ms)

            unp_nf = unp_metrics.non_finite_prediction_count
            sel_nf = sel_metrics.non_finite_prediction_count
            full_nf = full_metrics.non_finite_prediction_count

            unp_fail = (
                (heldout_base.accuracy - unp_metrics.accuracy) >= config.degradation_threshold
                or unp_nf > 0
                or unp_metrics.non_finite_loss_count > 0
            )
            sel_fail = (
                (heldout_base.accuracy - sel_metrics.accuracy) >= config.degradation_threshold
                or sel_nf > 0
                or sel_metrics.non_finite_loss_count > 0
            )
            full_fail = (
                (heldout_base.accuracy - full_metrics.accuracy) >= config.degradation_threshold
                or full_nf > 0
                or full_metrics.non_finite_loss_count > 0
            )

            held_records.append(
                HeldOutProtectionTrialRecord(
                    trial_index=idx,
                    seed=t_seed,
                    target_tensor=target_name,
                    target_in_protected_set=in_protected,
                    bit_indices=bit_indices,
                    baseline_accuracy=heldout_base.accuracy,
                    unprotected_accuracy=unp_metrics.accuracy,
                    selective_accuracy=sel_metrics.accuracy,
                    full_accuracy=full_metrics.accuracy,
                    unprotected_non_finite_preds=unp_nf,
                    selective_non_finite_preds=sel_nf,
                    full_non_finite_preds=full_nf,
                    selective_faults_detected=sel_outcome.faults_detected,
                    full_faults_detected=full_outcome.faults_detected,
                    selective_recovery_fraction=compute_recovery_fraction(
                        heldout_base.accuracy, unp_metrics.accuracy, sel_metrics.accuracy
                    ),
                    full_recovery_fraction=compute_recovery_fraction(
                        heldout_base.accuracy, unp_metrics.accuracy, full_metrics.accuracy
                    ),
                    unprotected_is_failure=unp_fail,
                    selective_is_failure=sel_fail,
                    full_is_failure=full_fail,
                )
            )

        n_held = len(held_records)
        unp_rate = wilson_score_interval(
            sum(1 for r in held_records if r.unprotected_is_failure),
            n_held,
            confidence_level=config.confidence_level,
        )
        sel_rate = wilson_score_interval(
            sum(1 for r in held_records if r.selective_is_failure),
            n_held,
            confidence_level=config.confidence_level,
        )
        full_rate = wilson_score_interval(
            sum(1 for r in held_records if r.full_is_failure),
            n_held,
            confidence_level=config.confidence_level,
        )

        warnings = [
            "Software-simulated parameter faults only; does not represent physical "
            "hardware faults.",
            "Selective top-K checkpointing protects ONLY the selected subset and does NOT "
            "guarantee protection against faults in unprotected tensors or activations.",
            "Finite discovery and held-out trial counts carry sampling uncertainty; ranking "
            "multiple tensors can reflect sampling noise.",
        ]
        if same_dataloader_warning:
            warnings.append(
                "Discovery and held-out phases shared the same dataloader instance; only the "
                "fault-injection seeds were held out."
            )
    finally:
        verify_model_unchanged(clean_model, clean_sha)

    return HeldOutSelectiveProtectionReport(
        experiment_id=config.experiment_id,
        model_id=model_id,
        model_sha256=clean_sha,
        original_model_unchanged=True,
        environment=capture_environment(),
        config=config,
        protected_tensors=protected_tensors,
        total_eligible_fp32_tensors=len(eligible_names),
        selective_memory_bytes=sel_mem,
        full_model_memory_bytes=full_mem,
        memory_savings_ratio=savings_ratio,
        baseline_accuracy_discovery=discovery_base.accuracy,
        baseline_accuracy_heldout=heldout_base.accuracy,
        discovery_ranking=discovery_ranking,
        heldout_trials=held_records,
        heldout_hit_count=held_hits,
        unprotected_failure_rate=unp_rate,
        selective_failure_rate=sel_rate,
        full_failure_rate=full_rate,
        mean_unprotected_latency_ms=round(float(np.mean(unp_latencies)), 4),
        mean_selective_latency_ms=round(float(np.mean(sel_latencies)), 4),
        mean_full_latency_ms=round(float(np.mean(full_latencies)), 4),
        wall_time_sec=round(time.perf_counter() - t0, 4),
        warnings=warnings,
    )
