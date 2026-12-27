"""Validated baseline evaluation configuration and result schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bitvigil.adapters.base import DatasetManifest
from bitvigil.metrics import BaselineMetrics
from bitvigil.models import ModelManifest
from bitvigil.provenance import EnvironmentReport


class BaselineConfig(BaseModel):
    """Strict configuration schema for a clean Phase 2 baseline evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    experiment_name: str = "baseline"
    model_name: str = "mobilenet_v3_small"
    weights_source: Literal["none", "local", "torchvision"] = "none"
    weights_path: Path | None = None
    dataset_kind: Literal["synthetic", "imagefolder_synset"] = "synthetic"
    dataset_root: Path | None = None
    label_map_path: Path | None = None
    split: str = "val"
    batch_size: int = Field(default=8, gt=0, le=256)
    max_samples: int | None = Field(default=16, gt=0)
    seed: int = 42
    device: Literal["cpu"] = "cpu"
    num_threads: int | None = Field(default=None, gt=0, le=64)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> BaselineConfig:
        if self.weights_source == "local" and self.weights_path is None:
            raise ValueError("weights_path is required when weights_source='local'.")
        if self.dataset_kind == "imagefolder_synset":
            if self.dataset_root is None:
                raise ValueError("dataset_root is required for dataset_kind='imagefolder_synset'.")
            if self.label_map_path is None:
                raise ValueError(
                    "label_map_path is required for dataset_kind='imagefolder_synset'."
                )
        return self


class BaselineRunResult(BaseModel):
    """Complete reproducible record produced by a clean baseline evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    config: BaselineConfig
    environment: EnvironmentReport
    model_manifest: ModelManifest
    dataset_manifest: DatasetManifest
    metrics: BaselineMetrics
    original_model_unchanged: bool
    warnings: list[str] = Field(default_factory=list)
