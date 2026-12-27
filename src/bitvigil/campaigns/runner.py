"""Multi-trial reproducible FP32 fault campaign runner (Phase 4)."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from bitvigil.adapters import PyTorchCNNAdapter
from bitvigil.adapters.base import DatasetManifest
from bitvigil.baseline import build_dataset_adapter
from bitvigil.config.campaign import CampaignConfig
from bitvigil.faults.models import (
    FAULT_MECHANISM_PARAM,
    DeterministicBitFlipFaultModel,
    FaultEvent,
    RandomBitFlipFaultModel,
)
from bitvigil.faults.replay import compute_fault_comparison
from bitvigil.injection import get_eligible_fp32_parameters, inject_fault_plan
from bitvigil.metrics import BaselineMetrics, evaluate_classification_model
from bitvigil.models import ModelManifest, verify_model_unchanged
from bitvigil.provenance import EnvironmentReport, capture_environment
from bitvigil.statistics import CampaignSummary, summarize_campaign_trials
from bitvigil.storage import write_run_bundle

TrialStatus = Literal["completed", "failed", "cancelled"]
CampaignStatus = Literal["completed", "partial", "cancelled"]

TRIAL_CSV_FIELDS: tuple[str, ...] = (
    "trial_index",
    "trial_id",
    "seed",
    "status",
    "target_tensors",
    "bit_indices",
    "bit_fields",
    "num_fault_events",
    "non_finite_param_count",
    "baseline_accuracy",
    "faulted_accuracy",
    "accuracy_delta_abs",
    "accuracy_delta_rel",
    "accuracy_retained",
    "baseline_loss",
    "faulted_loss",
    "non_finite_prediction_count",
    "non_finite_loss_count",
    "is_failure",
    "wall_time_sec",
    "error_message",
)

FAULT_EVENT_CSV_FIELDS: tuple[str, ...] = (
    "event_index",
    "trial_id",
    "fault_mechanism",
    "fault_kind",
    "tensor_name",
    "flat_index",
    "multi_index",
    "dtype",
    "bit_indices",
    "bit_fields",
    "before_hex",
    "after_hex",
    "before_value",
    "after_value",
    "before_class",
    "after_class",
    "is_before_finite",
    "is_after_finite",
    "timestamp_utc",
)


class TrialRecord(BaseModel):
    """Flat, exportable per-trial outcome record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_index: int
    trial_id: str
    seed: int
    status: TrialStatus
    target_tensors: list[str] = Field(default_factory=list)
    bit_indices: list[int] = Field(default_factory=list)
    bit_fields: list[str] = Field(default_factory=list)
    num_fault_events: int = 0
    non_finite_param_count: int = 0
    baseline_accuracy: float
    faulted_accuracy: float | None = None
    accuracy_delta_abs: float | None = None
    accuracy_delta_rel: float | None = None
    accuracy_retained: float | None = None
    baseline_loss: float | None = None
    faulted_loss: float | None = None
    non_finite_prediction_count: int | None = None
    non_finite_loss_count: int | None = None
    is_failure: bool | None = None
    wall_time_sec: float = 0.0
    error_message: str | None = None


class CampaignResult(BaseModel):
    """Complete immutable output of a multi-trial fault campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    campaign_id: str
    fault_mechanism: str = FAULT_MECHANISM_PARAM
    status: CampaignStatus
    config: CampaignConfig
    environment: EnvironmentReport
    model_manifest: ModelManifest
    dataset_manifest: DatasetManifest
    baseline_metrics: BaselineMetrics
    trials: list[TrialRecord] = Field(default_factory=list)
    fault_events: list[FaultEvent] = Field(default_factory=list)
    summary: CampaignSummary
    original_model_unchanged: bool
    warnings: list[str] = Field(default_factory=list)


def _derive_trial_seed(master_seed: int, trial_index: int) -> int:
    seq = np.random.SeedSequence([abs(master_seed), trial_index])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _trial_target_tensors(config: CampaignConfig, trial_index: int) -> list[str] | None:
    if config.strategy == "layer_restricted":
        return config.target_tensors
    if config.strategy == "stratified_by_layer":
        assert config.target_tensors is not None
        selected = config.target_tensors[trial_index % len(config.target_tensors)]
        return [selected]
    return None


class CampaignRunner:
    """Orchestrates isolated, bounded, cancellable FP32 fault campaigns on CPU."""

    def __init__(self, config: CampaignConfig) -> None:
        self.config = config
        self._cancelled = False

    def cancel(self) -> None:
        """Request graceful cancellation after the current trial finishes."""
        self._cancelled = True

    def run(self, *, output_dir: Path | None = None) -> CampaignResult:
        """Execute baseline once, run trials on disposable clones, and export artifacts."""
        self._cancelled = False
        cfg = self.config
        _seed_everything(cfg.baseline.seed)
        if cfg.baseline.num_threads is not None:
            torch.set_num_threads(cfg.baseline.num_threads)

        dataset_adapter = build_dataset_adapter(cfg.baseline)
        dataset_adapter.validate_dataset()
        dataset_manifest = dataset_adapter.get_dataset_identity()
        dataloader = dataset_adapter.load_dataset()

        model_adapter = PyTorchCNNAdapter(
            model_name=cfg.baseline.model_name,
            weights_source=cfg.baseline.weights_source,
            weights_path=cfg.baseline.weights_path,
            device=cfg.baseline.device,
            seed=cfg.baseline.seed,
        )
        source_model = model_adapter.load_model()
        model_manifest = model_adapter.inspect_model()

        # Pre-validate requested target tensors before running baseline or trials.
        if cfg.target_tensors is not None:
            eligible = get_eligible_fp32_parameters(source_model)
            missing = [t for t in cfg.target_tensors if t not in eligible]
            if missing:
                raise ValueError(
                    f"target_tensors not eligible torch.float32 parameters: {missing}."
                )

        baseline_metrics = model_adapter.evaluate(dataloader, batch_size=cfg.baseline.batch_size)
        verify_model_unchanged(source_model, model_manifest.model_sha256)

        trials: list[TrialRecord] = []
        all_events: list[FaultEvent] = []
        completed_deltas: list[float] = []
        completed_failures: list[bool] = []
        completed_nf_flags: list[bool] = []
        per_tensor_records: list[tuple[str, float, bool, bool]] = []
        failed_count = 0
        cancelled_count = 0

        try:
            for idx in range(cfg.num_trials):
                if self._cancelled:
                    cancelled_count = cfg.num_trials - idx
                    break

                trial_seed = _derive_trial_seed(cfg.seed, idx)
                trial_id = f"{cfg.campaign_id}-t{idx:03d}"
                trial_start = time.perf_counter()

                try:
                    if cfg.strategy == "no_fault":
                        plan = DeterministicBitFlipFaultModel(
                            [], seed=trial_seed
                        ).generate_fault_plan(
                            source_model,
                            model_id=model_manifest.model_id,
                            model_sha256=model_manifest.model_sha256,
                            plan_id=f"{trial_id}-plan",
                        )
                    else:
                        targets = _trial_target_tensors(cfg, idx)
                        plan = RandomBitFlipFaultModel(
                            seed=trial_seed,
                            num_values=cfg.values_per_trial,
                            bits_per_value=cfg.bits_per_value,
                            target_tensors=targets,
                            bit_field=cfg.bit_field,
                        ).generate_fault_plan(
                            source_model,
                            model_id=model_manifest.model_id,
                            model_sha256=model_manifest.model_sha256,
                            plan_id=f"{trial_id}-plan",
                        )

                    faulted_model, events = inject_fault_plan(
                        source_model,
                        plan,
                        trial_id=trial_id,
                    )
                    try:
                        faulted_metrics = evaluate_classification_model(
                            faulted_model,
                            dataloader,
                            device=cfg.baseline.device,
                            batch_size=cfg.baseline.batch_size,
                        )
                    finally:
                        del faulted_model

                    comp = compute_fault_comparison(baseline_metrics, faulted_metrics)
                    nf_params = sum(1 for e in events if not e.is_after_finite)
                    has_nf = (
                        faulted_metrics.non_finite_prediction_count > 0
                        or faulted_metrics.non_finite_loss_count > 0
                    )
                    is_fail = comp.accuracy_delta_abs >= cfg.degradation_threshold or has_nf
                    unique_tensors = sorted({e.tensor_name for e in events})
                    all_bits = [b for e in events for b in e.bit_indices]
                    all_fields = [str(f) for e in events for f in e.bit_fields]

                    wall_sec = round(time.perf_counter() - trial_start, 4)
                    record = TrialRecord(
                        trial_index=idx,
                        trial_id=trial_id,
                        seed=trial_seed,
                        status="completed",
                        target_tensors=unique_tensors,
                        bit_indices=all_bits,
                        bit_fields=all_fields,
                        num_fault_events=len(events),
                        non_finite_param_count=nf_params,
                        baseline_accuracy=baseline_metrics.accuracy,
                        faulted_accuracy=faulted_metrics.accuracy,
                        accuracy_delta_abs=comp.accuracy_delta_abs,
                        accuracy_delta_rel=comp.accuracy_delta_rel,
                        accuracy_retained=comp.accuracy_retained,
                        baseline_loss=baseline_metrics.mean_cross_entropy_loss,
                        faulted_loss=faulted_metrics.mean_cross_entropy_loss,
                        non_finite_prediction_count=faulted_metrics.non_finite_prediction_count,
                        non_finite_loss_count=faulted_metrics.non_finite_loss_count,
                        is_failure=is_fail,
                        wall_time_sec=wall_sec,
                    )
                    trials.append(record)
                    all_events.extend(events)
                    completed_deltas.append(comp.accuracy_delta_abs)
                    completed_failures.append(is_fail)
                    completed_nf_flags.append(has_nf)
                    for t_name in unique_tensors:
                        per_tensor_records.append(
                            (t_name, comp.accuracy_delta_abs, is_fail, has_nf)
                        )

                except Exception as exc:
                    failed_count += 1
                    wall_sec = round(time.perf_counter() - trial_start, 4)
                    trials.append(
                        TrialRecord(
                            trial_index=idx,
                            trial_id=trial_id,
                            seed=trial_seed,
                            status="failed",
                            baseline_accuracy=baseline_metrics.accuracy,
                            baseline_loss=baseline_metrics.mean_cross_entropy_loss,
                            wall_time_sec=wall_sec,
                            error_message=str(exc),
                        )
                    )
        except KeyboardInterrupt:
            self._cancelled = True
            cancelled_count = cfg.num_trials - len(trials)
        finally:
            verify_model_unchanged(source_model, model_manifest.model_sha256)

        sampling_label = "no_fault" if cfg.strategy == "no_fault" else "sampled"
        summary = summarize_campaign_trials(
            total_trials_planned=cfg.num_trials,
            completed_deltas=completed_deltas,
            completed_failures=completed_failures,
            completed_non_finite_flags=completed_nf_flags,
            per_tensor_records=per_tensor_records,
            failed_trials=failed_count,
            cancelled_trials=cancelled_count,
            sampling_label=sampling_label,
            degradation_threshold=cfg.degradation_threshold,
            confidence_level=cfg.confidence_level,
            bootstrap_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
            multi_value_attribution=cfg.values_per_trial > 1,
        )

        if cancelled_count > 0:
            status: CampaignStatus = "cancelled"
        elif failed_count > 0:
            status = "partial"
        else:
            status = "completed"

        result = CampaignResult(
            campaign_id=cfg.campaign_id,
            status=status,
            config=cfg,
            environment=capture_environment(),
            model_manifest=model_manifest,
            dataset_manifest=dataset_manifest,
            baseline_metrics=baseline_metrics,
            trials=trials,
            fault_events=all_events,
            summary=summary,
            original_model_unchanged=True,
            warnings=list(summary.warnings),
        )

        if output_dir is not None:
            write_campaign_artifacts(result, output_dir)

        return result


def write_campaign_artifacts(result: CampaignResult, output_dir: Path) -> Path:
    """Persist campaign JSON summaries, raw CSV tables, and manifest.sha256."""
    json_files = {
        "config.json": result.config.model_dump(mode="json"),
        "environment.json": result.environment.model_dump(mode="json"),
        "model_manifest.json": result.model_manifest.model_dump(mode="json"),
        "dataset_manifest.json": result.dataset_manifest.model_dump(mode="json"),
        "baseline.json": result.baseline_metrics.model_dump(mode="json"),
        "summary.json": {
            "campaign_id": result.campaign_id,
            "status": result.status,
            "fault_mechanism": result.fault_mechanism,
            "original_model_unchanged": result.original_model_unchanged,
            "summary": result.summary.model_dump(mode="json"),
        },
    }
    csv_files = {
        "trials.csv": (
            TRIAL_CSV_FIELDS,
            [t.model_dump(mode="json") for t in result.trials],
        ),
        "fault_events.csv": (
            FAULT_EVENT_CSV_FIELDS,
            [e.model_dump(mode="json") for e in result.fault_events],
        ),
    }
    return write_run_bundle(output_dir, json_files=json_files, csv_files=csv_files)


def run_campaign(config: CampaignConfig, *, output_dir: Path | None = None) -> CampaignResult:
    """Convenience entrypoint running a CampaignConfig end-to-end."""
    return CampaignRunner(config).run(output_dir=output_dir)
