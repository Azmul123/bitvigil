"""Unit tests for IEEE 754 binary32 (FP32) bit inspection and manipulation."""

from __future__ import annotations

import math

import pytest

from bitvigil.faults import (
    apply_bit_flips_uint32,
    bit_field_for_index,
    classify_fp32_bits,
    float32_to_uint32,
    format_hex_bits,
    inspect_fp32_bit_flip,
    safe_json_value,
    uint32_to_float32,
    validate_bit_index,
)
from bitvigil.utils import dump_json_strict


@pytest.mark.unit
def test_bit_field_partitioning_covers_all_32_bits() -> None:
    assert [bit_field_for_index(i) for i in range(0, 23)] == ["fraction"] * 23
    assert [bit_field_for_index(i) for i in range(23, 31)] == ["exponent"] * 8
    assert bit_field_for_index(31) == "sign"


@pytest.mark.unit
@pytest.mark.parametrize("bad_index", [-1, 32, 100, True, False])
def test_validate_bit_index_rejects_invalid_values(bad_index: int) -> None:
    with pytest.raises(ValueError):
        validate_bit_index(bad_index)


@pytest.mark.unit
def test_sign_exponent_and_fraction_flips_on_one_point_zero() -> None:
    # 1.0 in IEEE 754 binary32 is 0x3f800000 (sign=0, exp=127, frac=0)
    assert format_hex_bits(float32_to_uint32(1.0)) == "0x3f800000"

    # Sign bit (31): 1.0 -> -1.0
    sign_flip = inspect_fp32_bit_flip(1.0, 31)
    assert sign_flip.bit_field == "sign"
    assert sign_flip.after_hex == "0xbf800000"
    assert sign_flip.after_value == -1.0
    assert sign_flip.after_class == "normal"

    # Exponent bit (30): 0x3f800000 ^ 0x40000000 = 0x7f800000 (+Inf)
    exp_flip_inf = inspect_fp32_bit_flip(1.0, 30)
    assert exp_flip_inf.bit_field == "exponent"
    assert exp_flip_inf.after_hex == "0x7f800000"
    assert exp_flip_inf.after_class == "pos_inf"
    assert exp_flip_inf.after_value is None
    assert exp_flip_inf.is_after_finite is False

    # Exponent LSB (23): 127 -> 126 => 1.0 -> 0.5
    exp_flip_half = inspect_fp32_bit_flip(1.0, 23)
    assert exp_flip_half.after_value == 0.5
    assert exp_flip_half.after_class == "normal"

    # Fraction LSB (0): 1.0 -> 1.0 + 2^-23
    frac_flip = inspect_fp32_bit_flip(1.0, 0)
    assert frac_flip.bit_field == "fraction"
    assert frac_flip.after_value == pytest.approx(1.0 + 2**-23, rel=0.0, abs=1e-12)
    assert frac_flip.after_class == "normal"

    # Strict RFC 8259 JSON serialization must accept NaN/Inf inspection records.
    rendered = dump_json_strict(exp_flip_inf.model_dump(mode="json"))
    assert '"after_class": "pos_inf"' in rendered


@pytest.mark.unit
def test_subnormal_zero_neg_inf_and_nan_classification() -> None:
    assert classify_fp32_bits(0x00000000) == "zero"
    assert classify_fp32_bits(0x80000000) == "zero"  # -0.0
    assert classify_fp32_bits(0x00000001) == "subnormal"
    assert classify_fp32_bits(0x7F800000) == "pos_inf"
    assert classify_fp32_bits(0xFF800000) == "neg_inf"
    assert classify_fp32_bits(0x7FC00000) == "nan"
    assert classify_fp32_bits(0x7F800001) == "nan"

    # Flipping fraction bit on +Inf produces NaN
    nan_flip = inspect_fp32_bit_flip(math.inf, 0)
    assert nan_flip.before_class == "pos_inf"
    assert nan_flip.after_class == "nan"
    assert nan_flip.is_after_finite is False
    assert nan_flip.after_value is None
    assert safe_json_value(math.nan) is None


@pytest.mark.unit
def test_double_flip_involution_across_all_32_bits() -> None:
    values = [0.0, -0.0, 1.0, -3.25, 1e-40, 1e20, math.inf, -math.inf]
    for val in values:
        orig_bits = float32_to_uint32(val)
        for bit in range(32):
            flipped = apply_bit_flips_uint32(orig_bits, [bit])
            restored = apply_bit_flips_uint32(flipped, [bit])
            assert restored == orig_bits
            assert flipped != orig_bits
            # Roundtrip float sanity for non-NaN bit patterns
            if classify_fp32_bits(orig_bits) != "nan":
                assert float32_to_uint32(uint32_to_float32(restored)) == orig_bits


@pytest.mark.unit
def test_multi_bit_flip_order_and_empty_rejection() -> None:
    orig = float32_to_uint32(1.0)  # 0x3f800000
    # Flip sign (31) and fraction LSB (0)
    multi = apply_bit_flips_uint32(orig, [31, 0])
    assert format_hex_bits(multi) == "0xbf800001"
    with pytest.raises(ValueError, match="at least one bit position"):
        apply_bit_flips_uint32(orig, [])
