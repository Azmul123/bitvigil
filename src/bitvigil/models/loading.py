"""Safe weight loading and pretrained model metadata registry."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

SAFE_LOCAL_EXTENSIONS: frozenset[str] = frozenset({".safetensors", ".pt", ".pth"})
DEFAULT_MAX_WEIGHTS_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB guard for CPU hosts


class UnsupportedModelFormatError(ValueError):
    """Raised when attempting to load an unsupported or unsafe model artifact."""


class PretrainedModelSpec(BaseModel):
    """Declared metadata for a supported pretrained architecture (no weights embedded)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    weights_id: str
    num_classes: int
    input_size: tuple[int, int, int]
    resize_size: int
    crop_size: int
    normalize_mean: tuple[float, float, float]
    normalize_std: tuple[float, float, float]
    approx_weights_mb: float
    weights_url: str
    license_notes: str
    default_dtype: Literal["float32"] = "float32"


SUPPORTED_PRETRAINED_MODELS: dict[str, PretrainedModelSpec] = {
    "mobilenet_v3_small": PretrainedModelSpec(
        name="mobilenet_v3_small",
        weights_id="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        num_classes=1000,
        input_size=(3, 224, 224),
        resize_size=256,
        crop_size=224,
        normalize_mean=(0.485, 0.456, 0.406),
        normalize_std=(0.229, 0.224, 0.225),
        approx_weights_mb=9.8,
        weights_url="https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
        license_notes=(
            "torchvision (BSD-3-Clause); pretrained weights trained on ImageNet-1k "
            "(review ImageNet terms before redistribution)."
        ),
    ),
}


def get_pretrained_model_spec(name: str) -> PretrainedModelSpec:
    """Look up a supported pretrained model specification by name."""
    if name not in SUPPORTED_PRETRAINED_MODELS:
        supported = ", ".join(sorted(SUPPORTED_PRETRAINED_MODELS))
        raise ValueError(f"Unsupported model architecture '{name}'. Supported models: {supported}.")
    return SUPPORTED_PRETRAINED_MODELS[name]


def safe_load_state_dict(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_WEIGHTS_BYTES,
) -> dict[str, torch.Tensor]:
    """Load a weight-only state dictionary safely.

    Accepts:
    - `.safetensors` (preferred, zero-pickle format)
    - `.pt` / `.pth` loaded strictly with `torch.load(..., map_location="cpu", weights_only=True)`

    Arbitrary unsafe pickle deserialization is strictly disabled, and files exceeding
    `max_bytes` are rejected before loading into memory.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")
    if not path.is_file():
        raise FileNotFoundError(f"Model weight file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes > max_bytes:
        raise UnsupportedModelFormatError(
            f"Model weight file '{path.name}' ({size_bytes} bytes) exceeds "
            f"max_bytes limit ({max_bytes} bytes)."
        )

    suffix = path.suffix.lower()
    if suffix not in SAFE_LOCAL_EXTENSIONS:
        allowed = ", ".join(sorted(SAFE_LOCAL_EXTENSIONS))
        raise UnsupportedModelFormatError(
            f"Unsupported model file extension '{suffix}' for '{path}'. Allowed: {allowed}."
        )

    if suffix == ".safetensors":
        loaded = safetensors_load_file(str(path), device="cpu")
        return {k: v.contiguous() for k, v in loaded.items()}

    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise UnsupportedModelFormatError(
            f"Safe weights-only loading failed for '{path}'. Convert to .safetensors or ensure "
            f"the file contains a plain tensor state_dict. Details: {exc}"
        ) from exc

    if not isinstance(obj, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in obj.items()
    ):
        raise UnsupportedModelFormatError(
            f"Expected a dict[str, torch.Tensor] state_dict in '{path}', got {type(obj).__name__}."
        )
    return {k: v.contiguous() for k, v in obj.items()}


def safe_save_state_dict_safetensors(state_dict: dict[str, torch.Tensor], path: Path) -> Path:
    """Persist a detached CPU state dictionary in the safe `.safetensors` format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_state = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    safetensors_save_file(clean_state, str(path))
    return path
