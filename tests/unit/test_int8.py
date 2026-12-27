"""Unit tests for explicit INT8 quantization metadata and bit-flip semantics."""

from __future__ import annotations

import math

import pytest
import torch
from pydantic import ValidationError

from bitvigil.faults import (
    INT8QuantizationSpec,
    UnsupportedQuantizationError,
    dequantize_int8_tensor,
    inject_int8_tensor_bit_flip,
    inspect_int8_bit_flip,
    validate_int8_bit_index,
)


@pytest.mark.unit
def test_int8_per_tensor_symmetric_sign_flip_and_involution() -> None:
    spec = INT8QuantizationSpec(
        dtype="int8",
        scheme="per_tensor_symmetric",
        scale=[0.1],
        zero_point=[0],
    )
    # 0 -> 0x00, flip MSB bit 7 -> 0x80 (-128 in two's complement int8)
    info = inspect_int8_bit_flip(0, 7, spec)
    assert info.before_hex == "0x00"
    assert info.after_hex == "0x80"
    assert info.after_raw_int == -128
    assert info.before_dequantized == pytest.approx(0.0)
    assert info.after_dequantized == pytest.approx(-12.8)
    assert info.dequantized_delta == pytest.approx(-12.8)

    # Double-flip involution across all 8 bits
    for raw in (-128, -1, 0, 42, 127):
        for bit in range(8):
            once = inspect_int8_bit_flip(raw, bit, spec)
            twice = inspect_int8_bit_flip(once.after_raw_int, bit, spec)
            assert twice.after_raw_int == raw


@pytest.mark.unit
def test_uint8_asymmetric_and_per_channel_tensor_injection() -> None:
    spec_u8 = INT8QuantizationSpec(
        dtype="uint8",
        scheme="per_tensor_asymmetric",
        scale=[0.5],
        zero_point=[100],
    )
    u_info = inspect_int8_bit_flip(100, 0, spec_u8)
    assert u_info.after_raw_int == 101
    assert u_info.before_dequantized == pytest.approx(0.0)
    assert u_info.after_dequantized == pytest.approx(0.5)

    # Per-channel symmetric int8 tensor (2 output channels, distinct scales)
    spec_pc = INT8QuantizationSpec(
        dtype="int8",
        scheme="per_channel_symmetric",
        scale=[0.1, 0.5],
        zero_point=[0, 0],
        axis=0,
    )
    original = torch.tensor([[10, 20], [10, 20]], dtype=torch.int8)
    orig_copy = original.clone()
    corrupted, info = inject_int8_tensor_bit_flip(
        original, flat_index=2, bit_indices=[0], spec=spec_pc
    )
    assert torch.equal(original, orig_copy)  # original untouched
    assert info.scale == 0.5  # channel 1 scale used!
    assert info.after_raw_int == 11
    assert info.dequantized_delta == pytest.approx(0.5)

    dq = dequantize_int8_tensor(corrupted, spec_pc)
    assert dq[0, 0].item() == pytest.approx(1.0)
    assert dq[1, 0].item() == pytest.approx(5.5)


@pytest.mark.unit
def test_int8_invalid_quantization_metadata_fails_loudly() -> None:
    # Non-positive or NaN scale (Pydantic v2 wraps ValueError subclasses in ValidationError)
    with pytest.raises((UnsupportedQuantizationError, ValidationError), match=r"> 0"):
        INT8QuantizationSpec(
            dtype="int8", scheme="per_tensor_symmetric", scale=[0.0], zero_point=[0]
        )
    with pytest.raises((UnsupportedQuantizationError, ValidationError), match="finite"):
        INT8QuantizationSpec(
            dtype="int8", scheme="per_tensor_symmetric", scale=[math.nan], zero_point=[0]
        )
    # Symmetric int8 requires zero_point == 0
    with pytest.raises((UnsupportedQuantizationError, ValidationError), match="zero_point=0"):
        INT8QuantizationSpec(
            dtype="int8", scheme="per_tensor_symmetric", scale=[0.1], zero_point=[5]
        )
    # Per-channel requires axis
    with pytest.raises((UnsupportedQuantizationError, ValidationError), match="channel axis"):
        INT8QuantizationSpec(
            dtype="int8", scheme="per_channel_symmetric", scale=[0.1, 0.2], zero_point=[0, 0]
        )
    # Out-of-range bit index
    with pytest.raises(ValueError):
        validate_int8_bit_index(8)
    with pytest.raises(ValueError):
        validate_int8_bit_index(True)
