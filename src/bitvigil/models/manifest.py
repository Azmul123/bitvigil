"""Model metadata, canonical tensor manifests, and SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field


class ModelIntegrityError(RuntimeError):
    """Raised when a model's state dictionary no longer matches its expected SHA-256 checksum."""


class TensorInfo(BaseModel):
    """Metadata and SHA-256 digest for a single model parameter or buffer tensor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: str  # "parameter" or "buffer"
    shape: list[int]
    dtype: str
    numel: int
    nbytes: int
    is_floating_point: bool
    requires_grad: bool
    sha256: str


class ModelManifest(BaseModel):
    """Immutable identity and tensor inventory for a loaded model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    model_id: str
    architecture: str
    framework: str = "pytorch"
    weights_source: str
    weights_id: str | None = None
    device: str
    num_classes: int | None = None
    total_parameters: int
    trainable_parameters: int
    total_bytes: int
    dtypes: list[str] = Field(default_factory=list)
    model_sha256: str
    tensors: list[TensorInfo] = Field(default_factory=list)


def _tensor_canonical_bytes(tensor: torch.Tensor) -> bytes:
    """Return deterministic little-endian raw bytes for a CPU detached tensor copy."""
    cpu_tensor = tensor.detach().cpu().contiguous()
    if cpu_tensor.dtype == torch.bfloat16:
        return cpu_tensor.view(torch.uint16).numpy().tobytes()
    np_array: np.ndarray[Any, Any] = cpu_tensor.numpy()
    if np_array.dtype.byteorder == ">":
        np_array = np_array.byteswap().view(np_array.dtype.newbyteorder("<"))
    return np_array.tobytes()


def compute_tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute SHA-256 over a tensor's shape, dtype, and canonical raw bytes."""
    hasher = hashlib.sha256()
    header = f"{tuple(tensor.shape)}|{tensor.dtype}|".encode()
    hasher.update(header)
    hasher.update(_tensor_canonical_bytes(tensor))
    return hasher.hexdigest()


def compute_state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic canonical SHA-256 over all entries in a state dictionary."""
    hasher = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(compute_tensor_sha256(tensor).encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def build_model_manifest(
    model: torch.nn.Module,
    *,
    model_id: str,
    architecture: str,
    weights_source: str,
    weights_id: str | None = None,
    device: str = "cpu",
    num_classes: int | None = None,
) -> ModelManifest:
    """Build a complete tensor manifest and canonical SHA-256 without mutating the model."""
    tensors: list[TensorInfo] = []
    dtypes_seen: set[str] = set()
    total_params = 0
    trainable_params = 0
    total_bytes = 0

    for name, param in model.named_parameters():
        dtype_str = str(param.dtype)
        dtypes_seen.add(dtype_str)
        nbytes = param.numel() * param.element_size()
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
        total_bytes += nbytes
        tensors.append(
            TensorInfo(
                name=name,
                kind="parameter",
                shape=list(param.shape),
                dtype=dtype_str,
                numel=param.numel(),
                nbytes=nbytes,
                is_floating_point=param.is_floating_point(),
                requires_grad=param.requires_grad,
                sha256=compute_tensor_sha256(param),
            )
        )

    for name, buf in model.named_buffers():
        dtype_str = str(buf.dtype)
        dtypes_seen.add(dtype_str)
        nbytes = buf.numel() * buf.element_size()
        total_bytes += nbytes
        tensors.append(
            TensorInfo(
                name=name,
                kind="buffer",
                shape=list(buf.shape),
                dtype=dtype_str,
                numel=buf.numel(),
                nbytes=nbytes,
                is_floating_point=buf.is_floating_point(),
                requires_grad=False,
                sha256=compute_tensor_sha256(buf),
            )
        )

    tensors.sort(key=lambda t: (t.kind, t.name))
    model_sha256 = compute_state_dict_sha256(model.state_dict())

    return ModelManifest(
        model_id=model_id,
        architecture=architecture,
        weights_source=weights_source,
        weights_id=weights_id,
        device=device,
        num_classes=num_classes,
        total_parameters=total_params,
        trainable_parameters=trainable_params,
        total_bytes=total_bytes,
        dtypes=sorted(dtypes_seen),
        model_sha256=model_sha256,
        tensors=tensors,
    )


def verify_model_unchanged(model: torch.nn.Module, expected_sha256: str) -> str:
    """Verify the current model state matches the expected SHA-256 checksum."""
    actual = compute_state_dict_sha256(model.state_dict())
    if actual != expected_sha256:
        raise ModelIntegrityError(
            f"Model integrity check failed: expected SHA-256 {expected_sha256}, got {actual}."
        )
    return actual
