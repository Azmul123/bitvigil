"""Isolated cloned-state FP32 parameter fault injection engine."""

from __future__ import annotations

import copy
import math
from datetime import UTC, datetime

import numpy as np
import torch

from bitvigil.faults.fp32 import (
    apply_bit_flips_uint32,
    bit_field_for_index,
    classify_fp32_bits,
    float32_to_uint32,
    format_hex_bits,
    safe_json_value,
    uint32_to_float32,
)
from bitvigil.faults.models import FaultEvent, FaultPlan
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged


class FaultInjectionError(RuntimeError):
    """Raised when a fault cannot be validated or verified against the cloned parameter."""


def get_eligible_fp32_parameters(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """Return all eligible torch.float32 model parameters (excluding buffers)."""
    return {name: param for name, param in model.named_parameters() if param.dtype == torch.float32}


def _flat_to_multi_index(flat_index: int, shape: tuple[int, ...]) -> list[int]:
    if not shape:
        return []
    return [int(i) for i in np.unravel_index(flat_index, shape)]


def _validate_plan_against_model(model: torch.nn.Module, plan: FaultPlan) -> None:
    eligible = get_eligible_fp32_parameters(model)
    all_params = dict(model.named_parameters())

    for target in plan.targets:
        if target.tensor_name not in all_params:
            raise FaultInjectionError(
                f"Target tensor '{target.tensor_name}' is not a model parameter "
                "(buffers and missing tensors are not eligible)."
            )
        param = all_params[target.tensor_name]
        if param.dtype != torch.float32 or target.tensor_name not in eligible:
            raise FaultInjectionError(
                f"Target parameter '{target.tensor_name}' has dtype {param.dtype}; "
                "Phase 3 only supports torch.float32 parameters."
            )
        if not (0 <= target.flat_index < param.numel()):
            raise FaultInjectionError(
                f"flat_index {target.flat_index} out of bounds for '{target.tensor_name}' "
                f"(numel={param.numel()})."
            )
        if target.fault_kind != plan.fault_kind:
            raise FaultInjectionError(
                f"Target fault_kind '{target.fault_kind}' does not match plan '{plan.fault_kind}'."
            )


def inject_fault_plan(
    model: torch.nn.Module,
    plan: FaultPlan,
    *,
    trial_id: str = "trial-0",
) -> tuple[torch.nn.Module, list[FaultEvent]]:
    """Apply `plan` strictly to an isolated clone of `model` and verify source integrity.

    Guarantees:
    - Original model SHA-256 must match `plan.model_sha256` before injection.
    - All targets are validated before cloning; no failed injection is silently skipped.
    - Source model SHA-256 is re-verified in a `finally` block even if an exception occurs.
    - Every applied bit pattern is read back and asserted against the expected result.
    """
    source_sha = compute_state_dict_sha256(model.state_dict())
    if source_sha != plan.model_sha256:
        raise FaultInjectionError(
            f"Model SHA-256 mismatch for FaultPlan '{plan.plan_id}': "
            f"plan expects {plan.model_sha256}, source model is {source_sha}."
        )

    _validate_plan_against_model(model, plan)

    events: list[FaultEvent] = []
    try:
        faulted = copy.deepcopy(model)
        faulted.eval()
        for param in faulted.parameters():
            param.requires_grad_(False)

        clone_params = dict(faulted.named_parameters())
        now_utc = datetime.now(UTC).isoformat()

        with torch.no_grad():
            for event_idx, target in enumerate(plan.targets):
                param = clone_params[target.tensor_name]
                if not param.is_contiguous():
                    param.data = param.data.contiguous()

                flat_int_view = param.view(torch.int32).view(-1)
                before_bits = int(flat_int_view[target.flat_index].item()) & 0xFFFFFFFF
                raw_before = uint32_to_float32(before_bits)

                if target.fault_kind == "bit_flip":
                    expected_after_bits = apply_bit_flips_uint32(before_bits, target.bit_indices)
                    bit_fields = [bit_field_for_index(b) for b in target.bit_indices]
                    delta_val: float | None = None
                else:
                    assert target.perturbation_delta is not None
                    after_val_raw = np.float32(
                        np.float32(raw_before) + np.float32(target.perturbation_delta)
                    )
                    expected_after_bits = float32_to_uint32(float(after_val_raw))
                    bit_fields = []
                    delta_val = target.perturbation_delta

                # Write raw 32-bit pattern directly (preserves exact signaling NaN payloads).
                signed_bits = (
                    expected_after_bits - 0x100000000
                    if expected_after_bits >= 0x80000000
                    else expected_after_bits
                )
                flat_int_view[target.flat_index] = signed_bits

                readback_bits = int(flat_int_view[target.flat_index].item()) & 0xFFFFFFFF
                if readback_bits != expected_after_bits:
                    raise FaultInjectionError(
                        f"Bit verification failed on '{target.tensor_name}[{target.flat_index}]': "
                        f"expected {format_hex_bits(expected_after_bits)}, "
                        f"read back {format_hex_bits(readback_bits)}."
                    )

                before_exact = uint32_to_float32(before_bits)
                after_exact = uint32_to_float32(readback_bits)
                events.append(
                    FaultEvent(
                        event_index=event_idx,
                        trial_id=trial_id,
                        fault_kind=target.fault_kind,
                        tensor_name=target.tensor_name,
                        flat_index=target.flat_index,
                        multi_index=_flat_to_multi_index(target.flat_index, tuple(param.shape)),
                        dtype=str(param.dtype),
                        bit_indices=list(target.bit_indices),
                        bit_fields=bit_fields,
                        perturbation_delta=delta_val,
                        before_hex=format_hex_bits(before_bits),
                        after_hex=format_hex_bits(readback_bits),
                        before_value=safe_json_value(before_exact),
                        after_value=safe_json_value(after_exact),
                        before_class=classify_fp32_bits(before_bits),
                        after_class=classify_fp32_bits(readback_bits),
                        is_before_finite=math.isfinite(before_exact),
                        is_after_finite=math.isfinite(after_exact),
                        timestamp_utc=now_utc,
                    )
                )
    finally:
        verify_model_unchanged(model, source_sha)

    return faulted, events
