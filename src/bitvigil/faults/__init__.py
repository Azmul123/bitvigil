"""Fault models, IEEE 754 binary32 bit operations, plans, events, and replay."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from bitvigil.faults.activation import (
    FAULT_MECHANISM_ACTIVATION,
    ActivationFaultConfig,
    ActivationFaultEvent,
    run_with_activation_faults,
)
from bitvigil.faults.advanced import BurstBitFlipFaultModel
from bitvigil.faults.fp32 import (
    FP32BitField,
    FP32BitFlipInspection,
    FP32ValueClass,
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
from bitvigil.faults.int8 import (
    FAULT_MECHANISM_INT8_PARAM,
    INT8BitFlipInspection,
    INT8DType,
    INT8QuantizationSpec,
    QuantizationScheme,
    UnsupportedQuantizationError,
    dequantize_int8_tensor,
    dequantize_int8_value,
    inject_int8_tensor_bit_flip,
    inspect_int8_bit_flip,
    validate_int8_bit_index,
)
from bitvigil.faults.models import (
    FAULT_MECHANISM_PARAM,
    AdditivePerturbationFaultModel,
    BitFieldFilter,
    DeterministicBitFlipFaultModel,
    FaultEvent,
    FaultKind,
    FaultModel,
    FaultPlan,
    PlannedFault,
    RandomBitFlipFaultModel,
)

if TYPE_CHECKING:
    from bitvigil.faults.replay import (
        FaultComparison,
        FaultTrialResult,
        compute_fault_comparison,
        load_fault_plan,
        replay_fault_plan,
        run_fault_trial,
        write_fault_trial_artifacts,
    )

_REPLAY_EXPORTS = {
    "FaultComparison",
    "FaultTrialResult",
    "compute_fault_comparison",
    "load_fault_plan",
    "replay_fault_plan",
    "run_fault_trial",
    "write_fault_trial_artifacts",
}

__all__ = [
    "FAULT_MECHANISM_ACTIVATION",
    "FAULT_MECHANISM_INT8_PARAM",
    "FAULT_MECHANISM_PARAM",
    "ActivationFaultConfig",
    "ActivationFaultEvent",
    "AdditivePerturbationFaultModel",
    "BitFieldFilter",
    "BurstBitFlipFaultModel",
    "DeterministicBitFlipFaultModel",
    "FP32BitField",
    "FP32BitFlipInspection",
    "FP32ValueClass",
    "FaultComparison",
    "FaultEvent",
    "FaultKind",
    "FaultModel",
    "FaultPlan",
    "FaultTrialResult",
    "INT8BitFlipInspection",
    "INT8DType",
    "INT8QuantizationSpec",
    "PlannedFault",
    "QuantizationScheme",
    "RandomBitFlipFaultModel",
    "UnsupportedQuantizationError",
    "apply_bit_flips_uint32",
    "bit_field_for_index",
    "classify_fp32_bits",
    "compute_fault_comparison",
    "dequantize_int8_tensor",
    "dequantize_int8_value",
    "float32_to_uint32",
    "format_hex_bits",
    "inject_int8_tensor_bit_flip",
    "inspect_fp32_bit_flip",
    "inspect_int8_bit_flip",
    "load_fault_plan",
    "replay_fault_plan",
    "run_fault_trial",
    "run_with_activation_faults",
    "safe_json_value",
    "uint32_to_float32",
    "validate_bit_index",
    "validate_int8_bit_index",
    "write_fault_trial_artifacts",
]


def __getattr__(name: str) -> Any:
    if name in _REPLAY_EXPORTS:
        from bitvigil.faults import replay

        return getattr(replay, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
