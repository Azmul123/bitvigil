"""Abstract ModelAdapter and DatasetAdapter contracts (Blueprint §15.4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader

from bitvigil.metrics import BaselineMetrics
from bitvigil.models import ModelManifest


class DatasetManifest(BaseModel):
    """Immutable metadata describing a dataset split and its preprocessing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    dataset_id: str
    name: str
    source: str
    split: str
    sample_count: int
    num_classes_in_subset: int
    class_mapping: dict[str, int] = Field(default_factory=dict)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    dataset_sha256: str
    seed: int | None = None
    license_notes: str = "Verify dataset license and terms before redistribution."


class ModelAdapter(ABC):
    """Contract for framework/architecture-specific model adapters."""

    @abstractmethod
    def load_model(self) -> torch.nn.Module:
        """Load and return the model (read-only baseline use)."""

    @abstractmethod
    def inspect_model(self) -> ModelManifest:
        """Return full metadata, tensor manifest, and canonical SHA-256."""

    @abstractmethod
    def clone_model(self) -> torch.nn.Module:
        """Return a disposable deep copy of the model for isolated experiments."""

    @abstractmethod
    def get_parameter_manifest(self) -> ModelManifest:
        """Return the parameter/buffer manifest for the loaded model."""

    @abstractmethod
    def get_model_identity(self) -> dict[str, Any]:
        """Return compact identity metadata (id, architecture, SHA-256, source)."""

    @abstractmethod
    def evaluate(
        self,
        dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        *,
        batch_size: int = 16,
    ) -> BaselineMetrics:
        """Evaluate the baseline model cleanly and verify original weights stayed intact."""

    @abstractmethod
    def restore_original_state(self) -> None:
        """Restore the adapter's internal baseline model from its verified snapshot."""


class DatasetAdapter(ABC):
    """Contract for reproducible dataset loading and validation."""

    @abstractmethod
    def load_dataset(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        """Load and return a deterministic DataLoader."""

    @abstractmethod
    def validate_dataset(self) -> None:
        """Validate structure, class mapping, and shapes before evaluation."""

    @abstractmethod
    def get_dataset_identity(self) -> DatasetManifest:
        """Return dataset identity, sample count, and SHA-256 fingerprint."""

    @abstractmethod
    def get_preprocessing_manifest(self) -> dict[str, Any]:
        """Return exact preprocessing parameters used for evaluation."""
