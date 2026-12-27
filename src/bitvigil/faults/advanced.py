"""Advanced FP32 fault models: consecutive burst bit flips (Phase 5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch

from bitvigil.faults.models import FaultModel, FaultPlan, PlannedFault, _eligible_fp32_params_map


class BurstBitFlipFaultModel(FaultModel):
    """Inject consecutive multi-bit burst corruptions into eligible FP32 parameters."""

    def __init__(
        self,
        *,
        burst_length: int,
        start_bit: int | None = None,
        tensor_name: str | None = None,
        flat_index: int | None = None,
        target_tensors: Sequence[str] | None = None,
        seed: int = 42,
    ) -> None:
        self.burst_length = burst_length
        self.start_bit = start_bit
        self.tensor_name = tensor_name
        self.flat_index = flat_index
        self.target_tensors = list(target_tensors) if target_tensors is not None else None
        self.seed = seed

    def validate_config(self) -> None:
        if isinstance(self.burst_length, bool) or not (1 <= self.burst_length <= 32):
            raise ValueError(f"burst_length must be in [1, 32], got {self.burst_length}.")
        if self.start_bit is not None:
            if isinstance(self.start_bit, bool) or self.start_bit < 0:
                raise ValueError(f"start_bit must be a non-negative int, got {self.start_bit}.")
            if self.start_bit + self.burst_length > 32:
                raise ValueError(
                    f"Burst [start_bit={self.start_bit}, length={self.burst_length}] "
                    "exceeds 32-bit FP32 boundary."
                )
        if (self.tensor_name is None) != (self.flat_index is None):
            raise ValueError(
                "Specify both tensor_name and flat_index for deterministic burst targeting, "
                "or neither for seeded random selection."
            )

    def describe_fault(self) -> str:
        return (
            f"Software-simulated FP32 consecutive burst bit flip "
            f"(burst_length={self.burst_length}, start_bit={self.start_bit}, seed={self.seed})."
        )

    def generate_fault_plan(
        self,
        model: torch.nn.Module,
        *,
        model_id: str,
        model_sha256: str,
        plan_id: str = "burst-plan-0",
    ) -> FaultPlan:
        self.validate_config()
        eligible = _eligible_fp32_params_map(model)
        rng = np.random.default_rng(self.seed)

        if self.tensor_name is not None and self.flat_index is not None:
            if self.tensor_name not in eligible:
                raise ValueError(
                    f"Target tensor '{self.tensor_name}' is not an eligible torch.float32 "
                    "model parameter."
                )
            numel = eligible[self.tensor_name].numel()
            if not (0 <= self.flat_index < numel):
                raise ValueError(
                    f"flat_index {self.flat_index} out of bounds for '{self.tensor_name}' "
                    f"(numel={numel})."
                )
            chosen_tensor = self.tensor_name
            chosen_index = self.flat_index
            label: Literal["deterministic", "sampled", "no_fault"] = "deterministic"
        else:
            if self.target_tensors is None:
                names = sorted(eligible.keys())
            else:
                missing = [n for n in self.target_tensors if n not in eligible]
                if missing:
                    raise ValueError(
                        f"Target tensor(s) not eligible torch.float32 parameters: {missing}."
                    )
                names = sorted(dict.fromkeys(self.target_tensors))
            if not names:
                raise ValueError("No eligible torch.float32 parameters found.")
            weights = np.array([eligible[n].numel() for n in names], dtype=np.float64)
            chosen_tensor = names[int(rng.choice(len(names), p=weights / weights.sum()))]
            chosen_index = int(rng.integers(0, eligible[chosen_tensor].numel()))
            label = "sampled"

        max_start = 32 - self.burst_length
        start = (
            self.start_bit if self.start_bit is not None else int(rng.integers(0, max_start + 1))
        )
        bits = list(range(start, start + self.burst_length))

        return FaultPlan(
            plan_id=plan_id,
            fault_kind="bit_flip",
            model_id=model_id,
            model_sha256=model_sha256,
            seed=self.seed,
            sampling_label=label,
            description=self.describe_fault(),
            targets=[
                PlannedFault(
                    tensor_name=chosen_tensor,
                    flat_index=chosen_index,
                    fault_kind="bit_flip",
                    bit_indices=bits,
                )
            ],
        )
