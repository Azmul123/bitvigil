"""Explicit INT8 quantization metadata validation and bit-flip simulation.

INT8 raw bit patterns cannot be interpreted without quantization metadata
(signedness, scheme, scale, zero point, and channel axis). Unsupported or
incomplete quantization metadata fails loudly with UnsupportedQuantizationError.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, model_validator

INT8DType = Literal["int8", "uint8"]
QuantizationScheme = Literal[
    "per_tensor_symmetric",
    "per_tensor_asymmetric",
    "per_channel_symmetric",
    "per_channel_asymmetric",
]

FAULT_MECHANISM_INT8_PARAM = "software_simulated_int8_parameter_fault"


class UnsupportedQuantizationError(ValueError):
    """Raised when INT8 quantization metadata is missing, invalid, or unsupported."""


class INT8QuantizationSpec(BaseModel):
    """Validated quantization contract required before any INT8 fault operation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dtype: INT8DType
    scheme: QuantizationScheme
    scale: list[float]
    zero_point: list[int]
    axis: int | None = None

    @model_validator(mode="after")
    def _validate_spec(self) -> INT8QuantizationSpec:
        if not self.scale or not self.zero_point:
            raise UnsupportedQuantizationError("scale and zero_point must be non-empty.")
        if len(self.scale) != len(self.zero_point):
            raise UnsupportedQuantizationError(
                f"scale length ({len(self.scale)}) must match zero_point length "
                f"({len(self.zero_point)})."
            )
        for s in self.scale:
            if not math.isfinite(s) or s <= 0.0:
                raise UnsupportedQuantizationError(
                    f"All quantization scales must be finite and > 0, got {s}."
                )

        low, high = (-128, 127) if self.dtype == "int8" else (0, 255)
        for zp in self.zero_point:
            if isinstance(zp, bool) or not (low <= zp <= high):
                raise UnsupportedQuantizationError(
                    f"zero_point {zp} out of valid range [{low}, {high}] for {self.dtype}."
                )

        is_per_tensor = self.scheme.startswith("per_tensor_")
        is_symmetric = self.scheme.endswith("_symmetric")

        if is_per_tensor:
            if len(self.scale) != 1:
                raise UnsupportedQuantizationError(
                    f"Scheme '{self.scheme}' requires exactly 1 scale/zero_point."
                )
            if self.axis is not None:
                raise UnsupportedQuantizationError(
                    f"Scheme '{self.scheme}' cannot specify a channel axis."
                )
        else:
            if self.axis is None or self.axis < 0:
                raise UnsupportedQuantizationError(
                    f"Scheme '{self.scheme}' requires a non-negative channel axis."
                )

        if is_symmetric:
            expected_zp = 0 if self.dtype == "int8" else 128
            if any(zp != expected_zp for zp in self.zero_point):
                raise UnsupportedQuantizationError(
                    f"Symmetric {self.dtype} quantization requires zero_point={expected_zp}, "
                    f"got {self.zero_point}."
                )

        return self


class INT8BitFlipInspection(BaseModel):
    """Structured before/after view of an INT8 bit flip including dequantized values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fault_mechanism: str = FAULT_MECHANISM_INT8_PARAM
    dtype: INT8DType
    scheme: QuantizationScheme
    scale: float
    zero_point: int
    bit_indices: list[int]
    before_raw_int: int
    after_raw_int: int
    before_hex: str
    after_hex: str
    before_dequantized: float
    after_dequantized: float
    dequantized_delta: float


def validate_int8_bit_index(bit_index: int) -> int:
    """Validate that `bit_index` is an integer (not bool) in [0, 7]."""
    if isinstance(bit_index, bool) or not isinstance(bit_index, int):
        raise ValueError(f"bit_index must be an int, got {type(bit_index).__name__}.")
    if not (0 <= bit_index <= 7):
        raise ValueError(f"bit_index must be in [0, 7] for INT8, got {bit_index}.")
    return bit_index


def _int_to_u8(value: int, dtype: INT8DType) -> int:
    low, high = (-128, 127) if dtype == "int8" else (0, 255)
    if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
        raise ValueError(f"Value {value!r} out of range [{low}, {high}] for {dtype}.")
    return value & 0xFF


def _u8_to_int(byte: int, dtype: INT8DType) -> int:
    u = byte & 0xFF
    if dtype == "int8" and u >= 128:
        return u - 256
    return u


def dequantize_int8_value(raw_int: int, scale: float, zero_point: int) -> float:
    """Apply affine dequantization `(q - zero_point) * scale` in IEEE 754 float32.

    Matches `dequantize_int8_tensor()` (`torch.float32`) precision consistently.
    """
    q = np.float32(raw_int)
    zp = np.float32(zero_point)
    s = np.float32(scale)
    return float(np.float32((q - zp) * s))


def inspect_int8_bit_flip(
    raw_int: int,
    bit_indices: Sequence[int] | int,
    spec: INT8QuantizationSpec,
    *,
    channel_index: int = 0,
) -> INT8BitFlipInspection:
    """Inspect an INT8/UINT8 bit flip with explicit dequantization under `spec`."""
    indices = [bit_indices] if isinstance(bit_indices, int) else list(bit_indices)
    if not indices:
        raise ValueError("bit_indices must contain at least one bit position in [0, 7].")
    seen: set[int] = set()
    for idx in indices:
        validate_int8_bit_index(idx)
        if idx in seen:
            raise ValueError(
                f"Duplicate bit index {idx} in bit_indices would silently cancel via XOR."
            )
        seen.add(idx)

    if not (0 <= channel_index < len(spec.scale)):
        raise UnsupportedQuantizationError(
            f"channel_index {channel_index} out of bounds for {len(spec.scale)} channel(s)."
        )

    before_u8 = _int_to_u8(raw_int, spec.dtype)
    after_u8 = before_u8
    for idx in indices:
        after_u8 ^= 1 << idx
    after_int = _u8_to_int(after_u8, spec.dtype)

    scale = spec.scale[channel_index]
    zp = spec.zero_point[channel_index]
    before_dq = dequantize_int8_value(raw_int, scale, zp)
    after_dq = dequantize_int8_value(after_int, scale, zp)

    return INT8BitFlipInspection(
        dtype=spec.dtype,
        scheme=spec.scheme,
        scale=scale,
        zero_point=zp,
        bit_indices=indices,
        before_raw_int=raw_int,
        after_raw_int=after_int,
        before_hex=f"0x{before_u8:02x}",
        after_hex=f"0x{after_u8:02x}",
        before_dequantized=before_dq,
        after_dequantized=after_dq,
        dequantized_delta=float(np.float32(after_dq) - np.float32(before_dq)),
    )


def dequantize_int8_tensor(tensor: torch.Tensor, spec: INT8QuantizationSpec) -> torch.Tensor:
    """Dequantize an explicit int8/uint8 tensor to float32 using validated `spec`."""
    expected_dtype = torch.int8 if spec.dtype == "int8" else torch.uint8
    if tensor.dtype != expected_dtype:
        raise UnsupportedQuantizationError(
            f"Tensor dtype {tensor.dtype} does not match spec.dtype='{spec.dtype}'."
        )
    if spec.scheme.startswith("per_tensor_"):
        scale = torch.tensor(spec.scale[0], dtype=torch.float32, device=tensor.device)
        zp = torch.tensor(spec.zero_point[0], dtype=torch.float32, device=tensor.device)
        return (tensor.to(torch.float32) - zp) * scale

    assert spec.axis is not None
    if spec.axis >= tensor.ndim:
        raise UnsupportedQuantizationError(
            f"Channel axis {spec.axis} out of range for tensor shape {tuple(tensor.shape)}."
        )
    if tensor.shape[spec.axis] != len(spec.scale):
        raise UnsupportedQuantizationError(
            f"Tensor dim {spec.axis} size ({tensor.shape[spec.axis]}) does not match "
            f"scale length ({len(spec.scale)})."
        )
    view_shape = [1] * tensor.ndim
    view_shape[spec.axis] = len(spec.scale)
    scale_t = torch.tensor(spec.scale, dtype=torch.float32, device=tensor.device).view(view_shape)
    zp_t = torch.tensor(spec.zero_point, dtype=torch.float32, device=tensor.device).view(view_shape)
    return (tensor.to(torch.float32) - zp_t) * scale_t


def inject_int8_tensor_bit_flip(
    tensor: torch.Tensor,
    flat_index: int,
    bit_indices: Sequence[int],
    spec: INT8QuantizationSpec,
) -> tuple[torch.Tensor, INT8BitFlipInspection]:
    """Return a cloned int8/uint8 tensor with verified bit flip(s); original stays intact."""
    expected_dtype = torch.int8 if spec.dtype == "int8" else torch.uint8
    if tensor.dtype != expected_dtype:
        raise UnsupportedQuantizationError(
            f"Tensor dtype {tensor.dtype} does not match spec.dtype='{spec.dtype}'."
        )
    if not (0 <= flat_index < tensor.numel()):
        raise ValueError(f"flat_index {flat_index} out of bounds (numel={tensor.numel()}).")

    cloned = tensor.detach().clone().contiguous()
    flat = cloned.view(-1)
    raw_before = int(flat[flat_index].item())

    if spec.scheme.startswith("per_tensor_"):
        channel_idx = 0
    else:
        assert spec.axis is not None
        if spec.axis >= cloned.ndim:
            raise UnsupportedQuantizationError(
                f"Channel axis {spec.axis} out of range for shape {tuple(cloned.shape)}."
            )
        if cloned.shape[spec.axis] != len(spec.scale):
            raise UnsupportedQuantizationError(
                f"Tensor dim {spec.axis} size ({cloned.shape[spec.axis]}) does not match "
                f"scale length ({len(spec.scale)})."
            )
        coords = torch.unravel_index(torch.tensor(flat_index), cloned.shape)
        channel_idx = int(coords[spec.axis].item())

    info = inspect_int8_bit_flip(raw_before, bit_indices, spec, channel_index=channel_idx)
    flat[flat_index] = info.after_raw_int

    readback = int(flat[flat_index].item())
    if readback != info.after_raw_int:
        raise RuntimeError(
            f"INT8 bit verification failed: expected {info.after_raw_int}, got {readback}."
        )
    return cloned, info
