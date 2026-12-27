"""Reproducible multi-trial activation-fault campaign runner (WP-12.6).

Strictly separated from parameter-fault campaigns: every artifact is labeled
`software_simulated_activation_fault`. Forward hooks are always removed in `finally`
blocks, and original model parameters are verified unchanged via SHA-256.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader

from bitvigil.faults.activation import (
    FAULT_MECHANISM_ACTIVATION,
    ActivationFaultConfig,
    ActivationFaultEvent,
    run_with_activation_faults,
)
from bitvigil.faults.models import BitFieldFilter, _bit_positions_for_filter
from bitvigil.metrics import evaluate_classification_model
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged
from bitvigil.provenance import EnvironmentReport, capture_environment
from bitvigil.statistics import CampaignSummary, summarize_campaign_trials


class ActivationCampaignConfig(BaseModel):
    """Configuration for a bounded, reproducible activation-fault campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    campaign_id: str = "activation-campaign"
    seed: int = Field(default=42, ge=0)
    num_trials: int = Field(default=12, ge=1, le=500)
    target_modules: list[str]
    bit_field: BitFieldFilter = "any"
    bits_per_trial: int = Field(default=1, ge=1, le=32)
    only_call_index: int | None = Field(default=0, ge=0)
    degradation_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_resamples: int = Field(default=500, ge=0)
    batch_size: int = Field(default=16, ge=1)


class ActivationTrialRecord(BaseModel):
    """Complete per-trial outcome for one activation-fault injection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_index: int
    trial_id: str
    seed: int
    fault_mechanism: str = FAULT_MECHANISM_ACTIVATION
    module_name: str
    flat_index: int
    bit_indices: list[int]
    only_call_index: int | None
    events: list[ActivationFaultEvent] = Field(default_factory=list)
    baseline_accuracy: float
    faulted_accuracy: float
    accuracy_delta_abs: float
    non_finite_prediction_count: int
    non_finite_loss_count: int
    is_failure: bool
    wall_time_sec: float


class ActivationCampaignResult(BaseModel):
    """Aggregate result of a reproducible activation-fault campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    campaign_id: str
    fault_mechanism: str = FAULT_MECHANISM_ACTIVATION
    model_id: str
    model_sha256: str
    original_model_unchanged: bool
    config: ActivationCampaignConfig
    environment: EnvironmentReport
    baseline_accuracy: float
    module_activation_numels: dict[str, int]
    trials: list[ActivationTrialRecord]
    summary: CampaignSummary
    wall_time_sec: float


def _probe_activation_numels(
    model: torch.nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    target_modules: list[str],
    *,
    device: str,
) -> dict[str, int]:
    """Run one single batch forward pass to discover FP32 activation sizes safely."""
    modules = dict(model.named_modules())
    missing = [m for m in target_modules if m not in modules]
    if missing:
        raise ValueError(f"Activation target module(s) not found: {missing}.")

    first_batch = next(iter(dataloader), None)
    if first_batch is None:
        raise ValueError("Cannot probe activation shapes on an empty dataloader.")
    inputs, _ = first_batch
    x = inputs.to(device=device, dtype=torch.float32)

    sizes: dict[str, int] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_probe(mod_name: str) -> Any:
        def _probe(_mod: torch.nn.Module, _inp: Any, output: Any) -> None:
            if mod_name in sizes:
                return
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    f"Module '{mod_name}' produced {type(output).__name__}, expected torch.Tensor."
                )
            if output.dtype != torch.float32:
                raise RuntimeError(
                    f"Module '{mod_name}' activation dtype is {output.dtype}; "
                    "only torch.float32 activations are supported."
                )
            sizes[mod_name] = int(output.numel())

        return _probe

    was_training = model.training
    model.eval()
    try:
        for name in target_modules:
            handles.append(modules[name].register_forward_hook(_make_probe(name)))
        with torch.inference_mode():
            _ = model(x)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    unseen = [m for m in target_modules if m not in sizes or sizes[m] <= 0]
    if unseen:
        raise ValueError(f"Target module(s) produced no non-empty FP32 activation: {unseen}.")
    return sizes


def _spawn_trial_seeds(base_seed: int, count: int) -> list[int]:
    seq = np.random.SeedSequence(base_seed)
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in seq.spawn(count)]


def _build_activation_trial_config(
    config: ActivationCampaignConfig,
    module_sizes: dict[str, int],
    *,
    trial_index: int,
    trial_seed: int,
) -> ActivationFaultConfig:
    rng = np.random.default_rng(trial_seed)
    ordered_modules = sorted(dict.fromkeys(config.target_modules))
    mod_name = ordered_modules[trial_index % len(ordered_modules)]
    flat_index = int(rng.integers(0, module_sizes[mod_name]))
    bit_pool = _bit_positions_for_filter(config.bit_field)
    if config.bits_per_trial > len(bit_pool):
        raise ValueError(
            f"bits_per_trial={config.bits_per_trial} exceeds available bits "
            f"({len(bit_pool)}) for bit_field='{config.bit_field}'."
        )
    chosen_bits = sorted(
        int(b) for b in rng.choice(bit_pool, size=config.bits_per_trial, replace=False)
    )
    return ActivationFaultConfig(
        target_module_name=mod_name,
        flat_index=flat_index,
        bit_indices=chosen_bits,
        only_call_index=config.only_call_index,
    )


def run_activation_campaign(
    model: torch.nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    config: ActivationCampaignConfig,
    *,
    model_id: str = "model",
    device: str = "cpu",
) -> ActivationCampaignResult:
    """Execute a reproducible multi-trial FP32 activation-fault campaign."""
    if not config.target_modules:
        raise ValueError("target_modules must contain at least one module name.")

    t0 = time.perf_counter()
    clean_sha = compute_state_dict_sha256(model.state_dict())

    try:
        baseline = evaluate_classification_model(
            model, dataloader, device=device, batch_size=config.batch_size
        )
        module_sizes = _probe_activation_numels(
            model, dataloader, config.target_modules, device=device
        )
        trial_seeds = _spawn_trial_seeds(config.seed, config.num_trials)

        trials: list[ActivationTrialRecord] = []
        completed_deltas: list[float] = []
        completed_failures: list[bool] = []
        completed_nfs: list[bool] = []
        per_module_records: list[tuple[str, float, bool, bool]] = []

        for idx, t_seed in enumerate(trial_seeds):
            t_start = time.perf_counter()
            act_cfg = _build_activation_trial_config(
                config, module_sizes, trial_index=idx, trial_seed=t_seed
            )
            metrics, events = run_with_activation_faults(
                model,
                dataloader,
                [act_cfg],
                device=device,
                batch_size=config.batch_size,
            )
            delta_abs = round(baseline.accuracy - metrics.accuracy, 6)
            is_nf = metrics.non_finite_prediction_count > 0 or metrics.non_finite_loss_count > 0
            is_fail = delta_abs >= config.degradation_threshold or is_nf

            completed_deltas.append(delta_abs)
            completed_failures.append(is_fail)
            completed_nfs.append(is_nf)
            per_module_records.append((act_cfg.target_module_name, delta_abs, is_fail, is_nf))

            trials.append(
                ActivationTrialRecord(
                    trial_index=idx,
                    trial_id=f"{config.campaign_id}-t{idx:03d}",
                    seed=t_seed,
                    module_name=act_cfg.target_module_name,
                    flat_index=act_cfg.flat_index,
                    bit_indices=list(act_cfg.bit_indices),
                    only_call_index=act_cfg.only_call_index,
                    events=events,
                    baseline_accuracy=baseline.accuracy,
                    faulted_accuracy=metrics.accuracy,
                    accuracy_delta_abs=delta_abs,
                    non_finite_prediction_count=metrics.non_finite_prediction_count,
                    non_finite_loss_count=metrics.non_finite_loss_count,
                    is_failure=is_fail,
                    wall_time_sec=round(time.perf_counter() - t_start, 4),
                )
            )

        raw_summary = summarize_campaign_trials(
            total_trials_planned=config.num_trials,
            completed_deltas=completed_deltas,
            completed_failures=completed_failures,
            completed_non_finite_flags=completed_nfs,
            per_tensor_records=per_module_records,
            failed_trials=0,
            cancelled_trials=0,
            sampling_label="sampled",
            degradation_threshold=config.degradation_threshold,
            confidence_level=config.confidence_level,
            bootstrap_resamples=config.bootstrap_resamples,
            seed=config.seed,
        )
        # Ensure activation campaigns NEVER carry parameter-fault phrasing.
        act_warnings = [
            (
                "Software-simulated activation faults only (temporary forward hooks); "
                "parameters are unchanged and this does not represent physical hardware faults."
                if "parameter faults" in w
                else (
                    "Sampled activation campaign only; untested activation elements and bit "
                    "positions are NOT guaranteed safe."
                    if "untested parameters" in w
                    else w
                )
            )
            for w in raw_summary.warnings
        ]
        if config.only_call_index is not None:
            act_warnings.append(
                f"Single-batch activation scope: only forward call index "
                f"{config.only_call_index} per target module received a fault; remaining "
                "batches ran clean, which dilutes dataset-wide accuracy delta."
            )
        summary = raw_summary.model_copy(update={"warnings": act_warnings})
    finally:
        verify_model_unchanged(model, clean_sha)

    return ActivationCampaignResult(
        campaign_id=config.campaign_id,
        model_id=model_id,
        model_sha256=clean_sha,
        original_model_unchanged=True,
        config=config,
        environment=capture_environment(),
        baseline_accuracy=baseline.accuracy,
        module_activation_numels=module_sizes,
        trials=trials,
        summary=summary,
        wall_time_sec=round(time.perf_counter() - t0, 4),
    )


def replay_activation_trial(
    model: torch.nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    config: ActivationCampaignConfig,
    trial_index: int,
) -> ActivationTrialRecord:
    """Deterministically replay a single activation-campaign trial by index."""
    if not (0 <= trial_index < config.num_trials):
        raise ValueError(
            f"trial_index {trial_index} out of range for num_trials={config.num_trials}."
        )
    clean_sha = compute_state_dict_sha256(model.state_dict())
    try:
        baseline = evaluate_classification_model(
            model, dataloader, device="cpu", batch_size=config.batch_size
        )
        module_sizes = _probe_activation_numels(
            model, dataloader, config.target_modules, device="cpu"
        )
        trial_seed = _spawn_trial_seeds(config.seed, config.num_trials)[trial_index]
        t_start = time.perf_counter()
        act_cfg = _build_activation_trial_config(
            config, module_sizes, trial_index=trial_index, trial_seed=trial_seed
        )
        metrics, events = run_with_activation_faults(
            model,
            dataloader,
            [act_cfg],
            device="cpu",
            batch_size=config.batch_size,
        )
        delta_abs = round(baseline.accuracy - metrics.accuracy, 6)
        is_nf = metrics.non_finite_prediction_count > 0 or metrics.non_finite_loss_count > 0
        is_fail = delta_abs >= config.degradation_threshold or is_nf
    finally:
        verify_model_unchanged(model, clean_sha)

    return ActivationTrialRecord(
        trial_index=trial_index,
        trial_id=f"{config.campaign_id}-t{trial_index:03d}",
        seed=trial_seed,
        module_name=act_cfg.target_module_name,
        flat_index=act_cfg.flat_index,
        bit_indices=list(act_cfg.bit_indices),
        only_call_index=act_cfg.only_call_index,
        events=events,
        baseline_accuracy=baseline.accuracy,
        faulted_accuracy=metrics.accuracy,
        accuracy_delta_abs=delta_abs,
        non_finite_prediction_count=metrics.non_finite_prediction_count,
        non_finite_loss_count=metrics.non_finite_loss_count,
        is_failure=is_fail,
        wall_time_sec=round(time.perf_counter() - t_start, 4),
    )
