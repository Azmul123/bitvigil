"""Modular PyTorch CNN adapter supporting MobileNetV3-Small and extensible builders."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader
from torchvision import models

from bitvigil.adapters.base import ModelAdapter
from bitvigil.metrics import BaselineMetrics, evaluate_classification_model
from bitvigil.models import (
    ModelManifest,
    build_model_manifest,
    get_pretrained_model_spec,
    safe_load_state_dict,
    verify_model_unchanged,
)

WeightsSource = Literal["none", "local", "torchvision"]
ModelBuilder = Callable[[bool], tuple[torch.nn.Module, str | None]]


def _build_mobilenet_v3_small(pretrained: bool) -> tuple[torch.nn.Module, str | None]:
    if pretrained:
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        return models.mobilenet_v3_small(weights=weights), str(weights)
    return models.mobilenet_v3_small(weights=None), None


MODEL_BUILDERS: dict[str, ModelBuilder] = {
    "mobilenet_v3_small": _build_mobilenet_v3_small,
}


class PyTorchCNNAdapter(ModelAdapter):
    """CPU-friendly PyTorch CNN adapter with immutable baseline tracking.

    Additional architectures (such as `resnet18`) can be registered in `MODEL_BUILDERS`
    or supplied via `custom_model` without changing callers.
    """

    def __init__(
        self,
        model_name: str = "mobilenet_v3_small",
        *,
        weights_source: WeightsSource = "none",
        weights_path: Path | None = None,
        device: str = "cpu",
        seed: int | None = None,
        custom_model: torch.nn.Module | None = None,
        num_classes: int | None = None,
    ) -> None:
        if device != "cpu" and not torch.cuda.is_available():
            raise ValueError(f"Requested device '{device}' is unavailable on this host; use 'cpu'.")
        if weights_source == "local" and weights_path is None:
            raise ValueError("weights_path is required when weights_source='local'.")

        self.model_name = model_name
        self.weights_source = weights_source
        self.weights_path = weights_path
        self.device = device
        self.seed = seed
        self._custom_model = custom_model
        self._num_classes_override = num_classes

        self._model: torch.nn.Module | None = None
        self._baseline_state: dict[str, torch.Tensor] | None = None
        self._manifest: ModelManifest | None = None

    def load_model(self) -> torch.nn.Module:
        """Load the model once, freeze it in eval mode, and snapshot its clean FP32 state."""
        if self._model is not None:
            return self._model

        weights_id: str | None = None
        num_classes = self._num_classes_override

        if self._custom_model is not None:
            model = copy.deepcopy(self._custom_model)
            weights_id = "custom_module"
        else:
            if self.model_name not in MODEL_BUILDERS:
                supported = ", ".join(sorted(MODEL_BUILDERS))
                raise ValueError(
                    f"Unsupported model '{self.model_name}'. Registered builders: {supported}."
                )
            spec = get_pretrained_model_spec(self.model_name)
            num_classes = num_classes if num_classes is not None else spec.num_classes
            if self.seed is not None:
                torch.manual_seed(self.seed)
            builder = MODEL_BUILDERS[self.model_name]
            model, weights_id = builder(self.weights_source == "torchvision")

            if self.weights_source == "local":
                assert self.weights_path is not None
                state = safe_load_state_dict(self.weights_path)
                model.load_state_dict(state, strict=True)
                weights_id = str(self.weights_path.name)

        model = model.to(device=self.device, dtype=torch.float32)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self._model = model
        self._baseline_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self._manifest = build_model_manifest(
            model,
            model_id=self.model_name,
            architecture=model.__class__.__name__,
            weights_source=self.weights_source,
            weights_id=weights_id,
            device=self.device,
            num_classes=num_classes,
        )
        return self._model

    def inspect_model(self) -> ModelManifest:
        """Load if needed and return the immutable ModelManifest."""
        if self._manifest is None:
            self.load_model()
        assert self._manifest is not None
        return self._manifest

    def get_parameter_manifest(self) -> ModelManifest:
        """Alias returning the complete tensor manifest."""
        return self.inspect_model()

    def get_model_identity(self) -> dict[str, Any]:
        """Return compact model identity metadata suitable for reports and logs."""
        manifest = self.inspect_model()
        return {
            "model_id": manifest.model_id,
            "architecture": manifest.architecture,
            "framework": manifest.framework,
            "weights_source": manifest.weights_source,
            "weights_id": manifest.weights_id,
            "num_classes": manifest.num_classes,
            "total_parameters": manifest.total_parameters,
            "model_sha256": manifest.model_sha256,
        }

    def clone_model(self) -> torch.nn.Module:
        """Return an isolated FP32 deep copy on the target device."""
        model = self.load_model()
        cloned = copy.deepcopy(model)
        cloned.eval()
        for param in cloned.parameters():
            param.requires_grad_(False)
        return cloned

    def restore_original_state(self) -> None:
        """Restore the internal model from its immutable clean snapshot."""
        if self._model is None or self._baseline_state is None or self._manifest is None:
            raise RuntimeError("Model has not been loaded yet; nothing to restore.")
        self._model.load_state_dict(
            {k: v.to(device=self.device) for k, v in self._baseline_state.items()},
            strict=True,
        )
        verify_model_unchanged(self._model, self._manifest.model_sha256)

    def evaluate(
        self,
        dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        *,
        batch_size: int = 16,
    ) -> BaselineMetrics:
        """Run clean baseline evaluation and verify original model weights are unchanged."""
        model = self.load_model()
        manifest = self.inspect_model()
        verify_model_unchanged(model, manifest.model_sha256)
        metrics = evaluate_classification_model(
            model,
            dataloader,
            device=self.device,
            batch_size=batch_size,
        )
        verify_model_unchanged(model, manifest.model_sha256)
        return metrics
