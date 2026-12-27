"""Single-trial fault execution, baseline comparison, and exact FaultPlan replay."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from bitvigil.adapters import PyTorchCNNAdapter
from bitvigil.adapters.base import DatasetManifest
from bitvigil.config.baseline import BaselineConfig
from bitvigil.config.fault import FaultTrialConfig
from bitvigil.faults.models import (
    FAULT_MECHANISM_PARAM,
    AdditivePerturbationFaultModel,
    DeterministicBitFlipFaultModel,
    FaultEvent,
    FaultModel,
    FaultPlan,
    PlannedFault,
    RandomBitFlipFaultModel,
)
from bitvigil.injection.engine import inject_fault_plan
from bitvigil.metrics import BaselineMetrics, evaluate_classification_model
from bitvigil.models import ModelManifest, verify_model_unchanged
from bitvigil.provenance import EnvironmentReport, capture_environment
from bitvigil.utils import dump_json_strict


class FaultComparison(BaseModel):
    """Directional comparison between clean baseline and faulted model evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_accuracy: float
    faulted_accuracy: float
    accuracy_delta_abs: float  # B - F (positive means degradation)
    accuracy_delta_rel: float | None  # (B - F) / B when B > 0
    accuracy_retained: float | None  # F / B when B > 0
    baseline_top5_accuracy: float | None
    faulted_top5_accuracy: float | None
    baseline_loss: float | None
    faulted_loss: float | None
    loss_delta_abs: float | None  # F - B (positive means worse loss)
    baseline_non_finite_predictions: int
    faulted_non_finite_predictions: int
    baseline_non_finite_loss: int
    faulted_non_finite_loss: int


class FaultTrialResult(BaseModel):
    """Complete reproducible record for a single Phase 3 fault trial."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    trial_id: str
    fault_mechanism: str = FAULT_MECHANISM_PARAM
    config: FaultTrialConfig
    environment: EnvironmentReport
    model_manifest: ModelManifest
    dataset_manifest: DatasetManifest
    fault_plan: FaultPlan
    fault_events: list[FaultEvent] = Field(default_factory=list)
    baseline_metrics: BaselineMetrics
    faulted_metrics: BaselineMetrics
    comparison: FaultComparison
    original_model_unchanged: bool
    warnings: list[str] = Field(default_factory=list)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_fault_comparison(
    baseline: BaselineMetrics,
    faulted: BaselineMetrics,
) -> FaultComparison:
    """Compute directional fault-impact metrics cleanly handling zero baselines and non-finites."""
    d_abs = round(baseline.accuracy - faulted.accuracy, 6)
    if baseline.accuracy > 0:
        d_rel: float | None = round((baseline.accuracy - faulted.accuracy) / baseline.accuracy, 6)
        retained: float | None = round(faulted.accuracy / baseline.accuracy, 6)
    else:
        d_rel = None
        retained = None

    if baseline.mean_cross_entropy_loss is not None and faulted.mean_cross_entropy_loss is not None:
        loss_delta: float | None = round(
            faulted.mean_cross_entropy_loss - baseline.mean_cross_entropy_loss, 6
        )
    else:
        loss_delta = None

    return FaultComparison(
        baseline_accuracy=baseline.accuracy,
        faulted_accuracy=faulted.accuracy,
        accuracy_delta_abs=d_abs,
        accuracy_delta_rel=d_rel,
        accuracy_retained=retained,
        baseline_top5_accuracy=baseline.top5_accuracy,
        faulted_top5_accuracy=faulted.top5_accuracy,
        baseline_loss=baseline.mean_cross_entropy_loss,
        faulted_loss=faulted.mean_cross_entropy_loss,
        loss_delta_abs=loss_delta,
        baseline_non_finite_predictions=baseline.non_finite_prediction_count,
        faulted_non_finite_predictions=faulted.non_finite_prediction_count,
        baseline_non_finite_loss=baseline.non_finite_loss_count,
        faulted_non_finite_loss=faulted.non_finite_loss_count,
    )


def _build_fault_model(config: FaultTrialConfig) -> FaultModel:
    if config.mode == "no_fault":
        return DeterministicBitFlipFaultModel([], seed=config.seed)
    if config.mode == "deterministic_bit_flip":
        return DeterministicBitFlipFaultModel(config.targets, seed=config.seed)
    if config.mode == "additive_perturbation":
        return AdditivePerturbationFaultModel(config.targets, seed=config.seed)
    return RandomBitFlipFaultModel(
        seed=config.seed,
        num_values=config.num_values,
        bits_per_value=config.bits_per_value,
        target_tensors=config.target_tensors,
        bit_field=config.bit_field,
    )


def run_fault_trial(
    config: FaultTrialConfig,
    *,
    plan_override: FaultPlan | None = None,
    output_dir: Path | None = None,
) -> FaultTrialResult:
    """Execute one isolated FP32 fault trial and verify source model integrity."""
    _seed_everything(config.baseline.seed)
    if config.baseline.num_threads is not None:
        torch.set_num_threads(config.baseline.num_threads)

    from bitvigil.baseline import build_dataset_adapter

    dataset_adapter = build_dataset_adapter(config.baseline)
    dataset_adapter.validate_dataset()
    dataset_manifest = dataset_adapter.get_dataset_identity()
    dataloader = dataset_adapter.load_dataset()

    model_adapter = PyTorchCNNAdapter(
        model_name=config.baseline.model_name,
        weights_source=config.baseline.weights_source,
        weights_path=config.baseline.weights_path,
        device=config.baseline.device,
        seed=config.baseline.seed,
    )
    source_model = model_adapter.load_model()
    model_manifest = model_adapter.inspect_model()

    baseline_metrics = model_adapter.evaluate(dataloader, batch_size=config.baseline.batch_size)
    verify_model_unchanged(source_model, model_manifest.model_sha256)

    if plan_override is not None:
        plan = plan_override
    elif config.saved_plan_path is not None:
        plan = load_fault_plan(config.saved_plan_path)
    else:
        fault_model = _build_fault_model(config)
        plan = fault_model.generate_fault_plan(
            source_model,
            model_id=model_manifest.model_id,
            model_sha256=model_manifest.model_sha256,
            plan_id=f"{config.trial_id}-plan",
        )

    faulted_model, fault_events = inject_fault_plan(
        source_model,
        plan,
        trial_id=config.trial_id,
    )
    try:
        faulted_metrics = evaluate_classification_model(
            faulted_model,
            dataloader,
            device=config.baseline.device,
            batch_size=config.baseline.batch_size,
        )
    finally:
        verify_model_unchanged(source_model, model_manifest.model_sha256)

    comparison = compute_fault_comparison(baseline_metrics, faulted_metrics)
    warnings: list[str] = [
        "Software-simulated parameter fault only; does not represent physical hardware faults."
    ]
    non_finite_params = sum(1 for ev in fault_events if not ev.is_after_finite)
    if non_finite_params > 0:
        warnings.append(
            f"{non_finite_params} injected parameter value(s) became non-finite (NaN/Inf)."
        )
    if faulted_metrics.non_finite_prediction_count > 0:
        warnings.append(
            f"Faulted evaluation produced {faulted_metrics.non_finite_prediction_count} "
            "sample(s) with non-finite logits."
        )
    if faulted_metrics.non_finite_loss_count > 0:
        warnings.append(
            f"Faulted evaluation produced {faulted_metrics.non_finite_loss_count} "
            "sample(s) with non-finite cross-entropy loss."
        )
    if plan.sampling_label == "sampled":
        warnings.append("Sampled fault trial only; untested parameters are not guaranteed safe.")

    result = FaultTrialResult(
        trial_id=config.trial_id,
        config=config,
        environment=capture_environment(),
        model_manifest=model_manifest,
        dataset_manifest=dataset_manifest,
        fault_plan=plan,
        fault_events=fault_events,
        baseline_metrics=baseline_metrics,
        faulted_metrics=faulted_metrics,
        comparison=comparison,
        original_model_unchanged=True,
        warnings=warnings,
    )

    if output_dir is not None:
        write_fault_trial_artifacts(result, output_dir)

    return result


def load_fault_plan(path: Path) -> FaultPlan:
    """Load and validate a serialized FaultPlan JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"FaultPlan file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return FaultPlan.model_validate(raw)


def replay_fault_plan(
    plan_path: Path,
    baseline_config: BaselineConfig,
    *,
    trial_id: str = "replay-0",
    output_dir: Path | None = None,
) -> FaultTrialResult:
    """Replay a saved FaultPlan verbatim against the same checksum-verified model."""
    plan = load_fault_plan(plan_path)
    replay_targets: list[PlannedFault]
    if plan.sampling_label == "no_fault":
        replay_mode = "no_fault"
        replay_targets = []
    elif plan.sampling_label == "sampled":
        replay_mode = "random_bit_flip"
        replay_targets = []
    elif plan.fault_kind == "additive_perturbation":
        replay_mode = "additive_perturbation"
        replay_targets = list(plan.targets)
    else:
        replay_mode = "deterministic_bit_flip"
        replay_targets = list(plan.targets)

    cfg = FaultTrialConfig(
        trial_id=trial_id,
        baseline=baseline_config,
        mode=replay_mode,  # type: ignore[arg-type]
        fault_kind=plan.fault_kind,
        targets=replay_targets,
        seed=plan.seed if plan.seed is not None else baseline_config.seed,
        saved_plan_path=plan_path,
    )
    return run_fault_trial(cfg, plan_override=plan, output_dir=output_dir)


def write_fault_trial_artifacts(result: FaultTrialResult, output_dir: Path) -> Path:
    """Persist immutable fault-trial artifacts with cross-platform LF SHA-256 manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "config.json": result.config.model_dump(mode="json"),
        "environment.json": result.environment.model_dump(mode="json"),
        "model_manifest.json": result.model_manifest.model_dump(mode="json"),
        "dataset_manifest.json": result.dataset_manifest.model_dump(mode="json"),
        "fault_plan.json": result.fault_plan.model_dump(mode="json"),
        "fault_events.json": [ev.model_dump(mode="json") for ev in result.fault_events],
        "baseline.json": result.baseline_metrics.model_dump(mode="json"),
        "faulted.json": result.faulted_metrics.model_dump(mode="json"),
        "comparison.json": {
            "comparison": result.comparison.model_dump(mode="json"),
            "original_model_unchanged": result.original_model_unchanged,
            "warnings": result.warnings,
        },
    }
    hash_lines: list[str] = []
    for filename, payload in files.items():
        raw_bytes = (dump_json_strict(payload) + "\n").encode("utf-8")
        (output_dir / filename).write_bytes(raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        hash_lines.append(f"{digest}  {filename}")

    (output_dir / "manifest.sha256").write_bytes(("\n".join(hash_lines) + "\n").encode("utf-8"))
    return output_dir
