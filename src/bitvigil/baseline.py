"""Clean baseline evaluation workflow (Phase 2 — zero fault injection)."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from bitvigil.adapters import (
    DatasetAdapter,
    ImageFolderSynsetDatasetAdapter,
    PyTorchCNNAdapter,
    SyntheticClassificationDatasetAdapter,
)
from bitvigil.config.baseline import BaselineConfig, BaselineRunResult
from bitvigil.models import verify_model_unchanged
from bitvigil.provenance import capture_environment
from bitvigil.utils import dump_json_strict


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataset_adapter(config: BaselineConfig) -> DatasetAdapter:
    """Instantiate the configured DatasetAdapter cleanly."""
    if config.dataset_kind == "synthetic":
        num_samples = config.max_samples if config.max_samples is not None else 16
        return SyntheticClassificationDatasetAdapter(
            num_samples=num_samples,
            batch_size=config.batch_size,
            seed=config.seed,
        )
    assert config.dataset_root is not None
    assert config.label_map_path is not None
    return ImageFolderSynsetDatasetAdapter.from_label_map_file(
        root=config.dataset_root,
        label_map_path=config.label_map_path,
        model_name=config.model_name,
        split=config.split,
        batch_size=config.batch_size,
        max_samples=config.max_samples,
        seed=config.seed,
    )


def run_baseline(
    config: BaselineConfig,
    *,
    output_dir: Path | None = None,
) -> BaselineRunResult:
    """Run a reproducible clean baseline evaluation and verify original model immutability."""
    _seed_everything(config.seed)
    if config.num_threads is not None:
        torch.set_num_threads(config.num_threads)

    dataset_adapter = build_dataset_adapter(config)
    dataset_adapter.validate_dataset()
    dataset_manifest = dataset_adapter.get_dataset_identity()
    dataloader = dataset_adapter.load_dataset()

    model_adapter = PyTorchCNNAdapter(
        model_name=config.model_name,
        weights_source=config.weights_source,
        weights_path=config.weights_path,
        device=config.device,
        seed=config.seed,
    )
    model = model_adapter.load_model()
    model_manifest = model_adapter.inspect_model()

    metrics = model_adapter.evaluate(dataloader, batch_size=config.batch_size)
    verify_model_unchanged(model, model_manifest.model_sha256)

    warnings: list[str] = []
    if config.weights_source == "none":
        warnings.append(
            "Model initialized without pretrained weights (testing/structural baseline only)."
        )
    if config.dataset_kind == "synthetic":
        warnings.append(
            "Evaluated on deterministic synthetic tensors (pipeline validation only; "
            "not a real accuracy benchmark)."
        )
    if metrics.non_finite_prediction_count > 0:
        warnings.append(
            f"Observed {metrics.non_finite_prediction_count} sample(s) with non-finite logits."
        )

    result = BaselineRunResult(
        config=config,
        environment=capture_environment(),
        model_manifest=model_manifest,
        dataset_manifest=dataset_manifest,
        metrics=metrics,
        original_model_unchanged=True,
        warnings=warnings,
    )

    if output_dir is not None:
        write_baseline_artifacts(result, output_dir)

    return result


def write_baseline_artifacts(result: BaselineRunResult, output_dir: Path) -> Path:
    """Persist baseline artifacts and a SHA-256 manifest into an output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "config.json": result.config.model_dump(mode="json"),
        "environment.json": result.environment.model_dump(mode="json"),
        "model_manifest.json": result.model_manifest.model_dump(mode="json"),
        "dataset_manifest.json": result.dataset_manifest.model_dump(mode="json"),
        "baseline.json": {
            "metrics": result.metrics.model_dump(mode="json"),
            "original_model_unchanged": result.original_model_unchanged,
            "warnings": result.warnings,
        },
    }
    hash_lines: list[str] = []
    for filename, payload in files.items():
        raw_bytes = (dump_json_strict(payload) + "\n").encode("utf-8")
        target = output_dir / filename
        target.write_bytes(raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        hash_lines.append(f"{digest}  {filename}")

    (output_dir / "manifest.sha256").write_bytes(("\n".join(hash_lines) + "\n").encode("utf-8"))
    return output_dir
