"""IEEE 754 binary32 (FP32) bit-level inspection and manipulation utilities.

Bit-indexing convention (little-endian IEEE 754 binary32):
- Bit 31:      sign bit (1 bit)
- Bits 23..30: biased exponent (8 bits, bias = 127)
- Bits 0..22:  fraction / mantissa (23 bits; bit 0 is LSB)
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

FP32BitField = Literal["sign", "exponent", "fraction"]
FP32ValueClass = Literal["normal", "subnormal", "zero", "pos_inf", "neg_inf", "nan"]

SIGN_BIT = 31
EXPONENT_MASK = 0x7F800000
EXPONENT_SHIFT = 23
FRACTION_MASK = 0x007FFFFF
UINT32_MASK = 0xFFFFFFFF


class FP32BitFlipInspection(BaseModel):
    """Structured IEEE 754 binary32 before/after report for a single-bit flip."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bit_index: int
    bit_field: FP32BitField
    bit_before: int
    bit_after: int
    before_hex: str
    after_hex: str
    before_class: FP32ValueClass
    after_class: FP32ValueClass
    before_value: float | None
    after_value: float | None
    is_before_finite: bool
    is_after_finite: bool
    sign_before: int
    sign_after: int
    exponent_before: int
    exponent_after: int
    fraction_before: int
    fraction_after: int


def validate_bit_index(bit_index: int) -> int:
    """Validate that `bit_index` is an integer (not bool) in [0, 31]."""
    if isinstance(bit_index, bool) or not isinstance(bit_index, int):
        raise ValueError(f"bit_index must be an int, got {type(bit_index).__name__}.")
    if not (0 <= bit_index <= 31):
        raise ValueError(f"bit_index must be in [0, 31] for FP32, got {bit_index}.")
    return bit_index


def bit_field_for_index(bit_index: int) -> FP32BitField:
    """Return the IEEE 754 binary32 field containing `bit_index`."""
    idx = validate_bit_index(bit_index)
    if idx == SIGN_BIT:
        return "sign"
    if 23 <= idx <= 30:
        return "exponent"
    return "fraction"


def float32_to_uint32(value: float) -> int:
    """Pack a Python float as IEEE 754 binary32 and return its unsigned 32-bit pattern."""
    raw = struct.pack("<f", float(value))
    return int(struct.unpack("<I", raw)[0])


def uint32_to_float32(bits: int) -> float:
    """Interpret an unsigned 32-bit integer as IEEE 754 binary32."""
    if isinstance(bits, bool) or not isinstance(bits, int) or not (0 <= bits <= UINT32_MASK):
        raise ValueError(f"bits must be an int in [0, 0xFFFFFFFF], got {bits!r}.")
    raw = struct.pack("<I", bits)
    return float(struct.unpack("<f", raw)[0])


def format_hex_bits(bits: int) -> str:
    """Format an unsigned 32-bit integer as an 8-digit lowercase hex literal."""
    return f"0x{bits & UINT32_MASK:08x}"


def classify_fp32_bits(bits: int) -> FP32ValueClass:
    """Classify an IEEE 754 binary32 bit pattern without losing non-finite detail."""
    u = bits & UINT32_MASK
    sign = (u >> SIGN_BIT) & 1
    exp = (u & EXPONENT_MASK) >> EXPONENT_SHIFT
    frac = u & FRACTION_MASK
    if exp == 0xFF:
        if frac != 0:
            return "nan"
        return "neg_inf" if sign == 1 else "pos_inf"
    if exp == 0:
        return "zero" if frac == 0 else "subnormal"
    return "normal"


def safe_json_value(value: float) -> float | None:
    """Return `value` if finite, else None so RFC 8259 JSON serialization stays valid."""
    return float(value) if math.isfinite(value) else None


def apply_bit_flips_uint32(bits: int, bit_indices: Sequence[int]) -> int:
    """Flip each bit position in `bit_indices` via XOR on an unsigned 32-bit pattern."""
    if isinstance(bits, bool) or not isinstance(bits, int) or not (0 <= bits <= UINT32_MASK):
        raise ValueError(f"bits must be an int in [0, 0xFFFFFFFF], got {bits!r}.")
    if not bit_indices:
        raise ValueError("bit_indices must contain at least one bit position.")
    result = bits
    seen: set[int] = set()
    for raw_idx in bit_indices:
        idx = validate_bit_index(raw_idx)
        if idx in seen:
            raise ValueError(
                f"Duplicate bit index {idx} in bit_indices would silently cancel via XOR."
            )
        seen.add(idx)
        result ^= 1 << idx
    return result & UINT32_MASK


def inspect_fp32_bit_flip(value: float, bit_index: int) -> FP32BitFlipInspection:
    """Inspect the exact IEEE 754 binary32 effect of flipping one bit of `value`."""
    idx = validate_bit_index(bit_index)
    before_bits = float32_to_uint32(value)
    after_bits = apply_bit_flips_uint32(before_bits, (idx,))
    before_val = uint32_to_float32(before_bits)
    after_val = uint32_to_float32(after_bits)

    return FP32BitFlipInspection(
        bit_index=idx,
        bit_field=bit_field_for_index(idx),
        bit_before=(before_bits >> idx) & 1,
        bit_after=(after_bits >> idx) & 1,
        before_hex=format_hex_bits(before_bits),
        after_hex=format_hex_bits(after_bits),
        before_class=classify_fp32_bits(before_bits),
        after_class=classify_fp32_bits(after_bits),
        before_value=safe_json_value(before_val),
        after_value=safe_json_value(after_val),
        is_before_finite=math.isfinite(before_val),
        is_after_finite=math.isfinite(after_val),
        sign_before=(before_bits >> SIGN_BIT) & 1,
        sign_after=(after_bits >> SIGN_BIT) & 1,
        exponent_before=(before_bits & EXPONENT_MASK) >> EXPONENT_SHIFT,
        exponent_after=(after_bits & EXPONENT_MASK) >> EXPONENT_SHIFT,
        fraction_before=before_bits & FRACTION_MASK,
        fraction_after=after_bits & FRACTION_MASK,
    )
