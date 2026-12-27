"""Temporary forward-hook activation fault simulation (strictly separate from parameters)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch.utils.data import DataLoader

from bitvigil.faults.fp32 import (
    FP32BitField,
    FP32ValueClass,
    apply_bit_flips_uint32,
    bit_field_for_index,
    classify_fp32_bits,
    format_hex_bits,
    safe_json_value,
    uint32_to_float32,
    validate_bit_index,
)
from bitvigil.metrics import BaselineMetrics, evaluate_classification_model
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged

FAULT_MECHANISM_ACTIVATION = "software_simulated_activation_fault"


class ActivationFaultConfig(BaseModel):
    """Configuration targeting one intermediate FP32 activation element via forward hook."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_module_name: str
    flat_index: int = Field(ge=0)
    bit_indices: list[int]
    only_call_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_bits(self) -> ActivationFaultConfig:
        if not self.bit_indices:
            raise ValueError("bit_indices must contain at least one bit position.")
        seen: set[int] = set()
        for idx in self.bit_indices:
            validate_bit_index(idx)
            if idx in seen:
                raise ValueError(
                    f"Duplicate bit index {idx} in bit_indices would silently cancel via XOR."
                )
            seen.add(idx)
        return self


class ActivationFaultEvent(BaseModel):
    """Audit record for a fault injected into an intermediate forward activation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fault_mechanism: str = FAULT_MECHANISM_ACTIVATION
    module_name: str
    call_index: int
    flat_index: int
    bit_indices: list[int]
    bit_fields: list[FP32BitField]
    before_hex: str
    after_hex: str
    before_value: float | None
    after_value: float | None
    before_class: FP32ValueClass
    after_class: FP32ValueClass
    is_before_finite: bool
    is_after_finite: bool


def run_with_activation_faults(
    model: torch.nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    configs: Sequence[ActivationFaultConfig],
    *,
    device: str = "cpu",
    batch_size: int = 16,
) -> tuple[BaselineMetrics, list[ActivationFaultEvent]]:
    """Evaluate `model` with temporary FP32 activation-fault hooks (parameters never mutated).

    All hooks are guaranteed to be removed in a `finally` block, and the model's
    canonical SHA-256 is verified before and after execution.
    """
    modules = dict(model.named_modules())
    for cfg in configs:
        if cfg.target_module_name not in modules:
            raise ValueError(f"Activation target module '{cfg.target_module_name}' not found.")

    source_sha = compute_state_dict_sha256(model.state_dict())
    events: list[ActivationFaultEvent] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(cfg: ActivationFaultConfig) -> Any:
        # Per-hook counter prevents multiple configs on the same module from colliding.
        hook_call_count = 0

        def _hook(_mod: torch.nn.Module, _inputs: Any, output: Any) -> Any:
            nonlocal hook_call_count
            call_idx = hook_call_count
            hook_call_count += 1
            if cfg.only_call_index is not None and call_idx != cfg.only_call_index:
                return output
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    f"Module '{cfg.target_module_name}' returned {type(output).__name__}, "
                    "expected torch.Tensor for activation fault injection."
                )
            if output.dtype != torch.float32:
                raise RuntimeError(
                    f"Activation tensor from '{cfg.target_module_name}' has dtype {output.dtype}; "
                    "only torch.float32 activations are supported."
                )
            if cfg.flat_index >= output.numel():
                raise ValueError(
                    f"flat_index {cfg.flat_index} out of bounds for activation from "
                    f"'{cfg.target_module_name}' (numel={output.numel()})."
                )

            corrupted = output.clone().contiguous()
            flat_int = corrupted.view(torch.int32).view(-1)
            before_bits = int(flat_int[cfg.flat_index].item()) & 0xFFFFFFFF
            after_bits = apply_bit_flips_uint32(before_bits, cfg.bit_indices)
            signed_after = after_bits - 0x100000000 if after_bits >= 0x80000000 else after_bits
            flat_int[cfg.flat_index] = signed_after
            readback = int(flat_int[cfg.flat_index].item()) & 0xFFFFFFFF
            if readback != after_bits:
                raise RuntimeError("Activation bit verification failed on cloned output tensor.")

            before_val = uint32_to_float32(before_bits)
            after_val = uint32_to_float32(readback)
            events.append(
                ActivationFaultEvent(
                    module_name=cfg.target_module_name,
                    call_index=call_idx,
                    flat_index=cfg.flat_index,
                    bit_indices=list(cfg.bit_indices),
                    bit_fields=[bit_field_for_index(b) for b in cfg.bit_indices],
                    before_hex=format_hex_bits(before_bits),
                    after_hex=format_hex_bits(readback),
                    before_value=safe_json_value(before_val),
                    after_value=safe_json_value(after_val),
                    before_class=classify_fp32_bits(before_bits),
                    after_class=classify_fp32_bits(readback),
                    is_before_finite=math.isfinite(before_val),
                    is_after_finite=math.isfinite(after_val),
                )
            )
            return corrupted

        return _hook

    try:
        for cfg in configs:
            handles.append(modules[cfg.target_module_name].register_forward_hook(_make_hook(cfg)))
        metrics = evaluate_classification_model(
            model,
            dataloader,
            device=device,
            batch_size=batch_size,
        )
    finally:
        for handle in handles:
            handle.remove()
        verify_model_unchanged(model, source_sha)

    return metrics, events
