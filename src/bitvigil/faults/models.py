"""FaultModel interfaces, FaultPlan, FaultEvent, and FP32 fault model implementations."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bitvigil.faults.fp32 import FP32BitField, FP32ValueClass, validate_bit_index

FaultKind = Literal["bit_flip", "additive_perturbation"]
BitFieldFilter = Literal["any", "sign", "exponent", "fraction"]

FAULT_MECHANISM_PARAM = "software_simulated_parameter_fault"


def _bit_positions_for_filter(bit_field: BitFieldFilter) -> tuple[int, ...]:
    if bit_field == "sign":
        return (31,)
    if bit_field == "exponent":
        return tuple(range(23, 31))
    if bit_field == "fraction":
        return tuple(range(0, 23))
    return tuple(range(0, 32))


class PlannedFault(BaseModel):
    """A single scheduled parameter fault inside a deterministic FaultPlan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tensor_name: str
    flat_index: int = Field(ge=0)
    fault_kind: FaultKind
    bit_indices: list[int] = Field(default_factory=list)
    perturbation_delta: float | None = None

    @model_validator(mode="after")
    def _validate_kind_fields(self) -> PlannedFault:
        if self.fault_kind == "bit_flip":
            if not self.bit_indices:
                raise ValueError("bit_flip requires at least one bit index in bit_indices.")
            seen: set[int] = set()
            for idx in self.bit_indices:
                validate_bit_index(idx)
                if idx in seen:
                    raise ValueError(
                        f"Duplicate bit index {idx} in bit_indices would silently cancel via XOR."
                    )
                seen.add(idx)
            if self.perturbation_delta is not None:
                raise ValueError("bit_flip cannot specify perturbation_delta.")
        else:
            if self.bit_indices:
                raise ValueError("additive_perturbation cannot specify bit_indices.")
            if self.perturbation_delta is None or not math.isfinite(self.perturbation_delta):
                raise ValueError("additive_perturbation requires a finite perturbation_delta.")
        return self


class FaultPlan(BaseModel):
    """Immutable, replayable description of every fault scheduled for one trial."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    plan_id: str
    fault_mechanism: str = FAULT_MECHANISM_PARAM
    fault_kind: FaultKind
    model_id: str
    model_sha256: str
    seed: int | None = None
    sampling_label: Literal["deterministic", "sampled", "no_fault"] = "deterministic"
    description: str
    excluded_note: str = (
        "Eligible targets restricted to torch.float32 model parameters only. "
        "Buffers (e.g., int64 BatchNorm counters), activations, runtime ops, and "
        "physical hardware memory are excluded."
    )
    targets: list[PlannedFault] = Field(default_factory=list)


class FaultEvent(BaseModel):
    """Exact audit record emitted for each applied parameter fault."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_index: int
    trial_id: str
    fault_mechanism: str = FAULT_MECHANISM_PARAM
    fault_kind: FaultKind
    tensor_name: str
    flat_index: int
    multi_index: list[int]
    dtype: str
    bit_indices: list[int] = Field(default_factory=list)
    bit_fields: list[FP32BitField] = Field(default_factory=list)
    perturbation_delta: float | None = None
    before_hex: str
    after_hex: str
    before_value: float | None
    after_value: float | None
    before_class: FP32ValueClass
    after_class: FP32ValueClass
    is_before_finite: bool
    is_after_finite: bool
    timestamp_utc: str


class FaultModel(ABC):
    """Contract for software-simulated fault models producing replayable FaultPlans."""

    @abstractmethod
    def validate_config(self) -> None:
        """Validate fault model settings before inspecting or cloning models."""

    @abstractmethod
    def generate_fault_plan(
        self,
        model: torch.nn.Module,
        *,
        model_id: str,
        model_sha256: str,
        plan_id: str = "plan-0",
    ) -> FaultPlan:
        """Generate an immutable, replayable FaultPlan for eligible FP32 parameters."""

    @abstractmethod
    def describe_fault(self) -> str:
        """Return a concise scientific description of the fault semantics."""


def _eligible_fp32_params_map(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {name: param for name, param in model.named_parameters() if param.dtype == torch.float32}


class DeterministicBitFlipFaultModel(FaultModel):
    """Inject explicit single-bit or multi-bit flips at specified FP32 parameter coordinates."""

    def __init__(
        self,
        targets: Sequence[PlannedFault],
        *,
        seed: int | None = None,
    ) -> None:
        self.targets = list(targets)
        self.seed = seed

    def validate_config(self) -> None:
        for target in self.targets:
            if target.fault_kind != "bit_flip":
                raise ValueError(
                    "DeterministicBitFlipFaultModel only accepts fault_kind='bit_flip'."
                )

    def describe_fault(self) -> str:
        return (
            f"Deterministic software-simulated FP32 bit flip(s) "
            f"across {len(self.targets)} parameter target(s)."
        )

    def generate_fault_plan(
        self,
        model: torch.nn.Module,
        *,
        model_id: str,
        model_sha256: str,
        plan_id: str = "plan-0",
    ) -> FaultPlan:
        self.validate_config()
        eligible = _eligible_fp32_params_map(model)
        for target in self.targets:
            if target.tensor_name not in eligible:
                raise ValueError(
                    f"Target tensor '{target.tensor_name}' is not an eligible torch.float32 "
                    "model parameter."
                )
            numel = eligible[target.tensor_name].numel()
            if target.flat_index >= numel:
                raise ValueError(
                    f"flat_index {target.flat_index} out of bounds for "
                    f"'{target.tensor_name}' (numel={numel})."
                )
        label: Literal["deterministic", "sampled", "no_fault"] = (
            "no_fault" if not self.targets else "deterministic"
        )
        return FaultPlan(
            plan_id=plan_id,
            fault_kind="bit_flip",
            model_id=model_id,
            model_sha256=model_sha256,
            seed=self.seed,
            sampling_label=label,
            description=self.describe_fault(),
            targets=list(self.targets),
        )


class RandomBitFlipFaultModel(FaultModel):
    """Seeded random FP32 parameter bit flips with optional tensor and bit-field restriction."""

    def __init__(
        self,
        *,
        seed: int,
        num_values: int = 1,
        bits_per_value: int = 1,
        target_tensors: Sequence[str] | None = None,
        bit_field: BitFieldFilter = "any",
    ) -> None:
        self.seed = seed
        self.num_values = num_values
        self.bits_per_value = bits_per_value
        self.target_tensors = list(target_tensors) if target_tensors is not None else None
        self.bit_field = bit_field

    def validate_config(self) -> None:
        if self.num_values < 0:
            raise ValueError(f"num_values must be >= 0, got {self.num_values}.")
        if not (1 <= self.bits_per_value <= 32):
            raise ValueError(f"bits_per_value must be in [1, 32], got {self.bits_per_value}.")
        pool = _bit_positions_for_filter(self.bit_field)
        if self.bits_per_value > len(pool):
            raise ValueError(
                f"bits_per_value={self.bits_per_value} exceeds available bits "
                f"({len(pool)}) for bit_field='{self.bit_field}'."
            )

    def describe_fault(self) -> str:
        scope = (
            f"tensors={self.target_tensors}"
            if self.target_tensors is not None
            else "all eligible torch.float32 parameters"
        )
        return (
            f"Seeded random FP32 bit flip (seed={self.seed}, num_values={self.num_values}, "
            f"bits_per_value={self.bits_per_value}, bit_field={self.bit_field}, {scope})."
        )

    def generate_fault_plan(
        self,
        model: torch.nn.Module,
        *,
        model_id: str,
        model_sha256: str,
        plan_id: str = "plan-0",
    ) -> FaultPlan:
        self.validate_config()
        eligible = _eligible_fp32_params_map(model)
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
            raise ValueError("No eligible torch.float32 parameters found for fault injection.")

        if self.num_values == 0:
            return FaultPlan(
                plan_id=plan_id,
                fault_kind="bit_flip",
                model_id=model_id,
                model_sha256=model_sha256,
                seed=self.seed,
                sampling_label="no_fault",
                description=self.describe_fault(),
                targets=[],
            )

        rng = np.random.default_rng(self.seed)
        bit_pool = _bit_positions_for_filter(self.bit_field)
        weights = np.array([eligible[n].numel() for n in names], dtype=np.float64)
        probs = weights / weights.sum()

        planned: list[PlannedFault] = []
        chosen_coords: set[tuple[str, int]] = set()
        total_elements = int(weights.sum())
        if self.num_values > total_elements:
            raise ValueError(
                f"num_values={self.num_values} exceeds total eligible elements ({total_elements})."
            )

        while len(planned) < self.num_values:
            name_idx = int(rng.choice(len(names), p=probs))
            t_name = names[name_idx]
            flat_idx = int(rng.integers(0, eligible[t_name].numel()))
            coord = (t_name, flat_idx)
            if coord in chosen_coords:
                continue
            chosen_coords.add(coord)
            chosen_bits = sorted(
                int(b) for b in rng.choice(bit_pool, size=self.bits_per_value, replace=False)
            )
            planned.append(
                PlannedFault(
                    tensor_name=t_name,
                    flat_index=flat_idx,
                    fault_kind="bit_flip",
                    bit_indices=chosen_bits,
                )
            )

        return FaultPlan(
            plan_id=plan_id,
            fault_kind="bit_flip",
            model_id=model_id,
            model_sha256=model_sha256,
            seed=self.seed,
            sampling_label="sampled",
            description=self.describe_fault(),
            targets=planned,
        )


class AdditivePerturbationFaultModel(FaultModel):
    """Explicit numerical additive perturbation (distinct from bit-flip fault injection)."""

    def __init__(self, targets: Sequence[PlannedFault], *, seed: int | None = None) -> None:
        self.targets = list(targets)
        self.seed = seed

    def validate_config(self) -> None:
        for target in self.targets:
            if target.fault_kind != "additive_perturbation":
                raise ValueError(
                    "AdditivePerturbationFaultModel only accepts "
                    "fault_kind='additive_perturbation'."
                )

    def describe_fault(self) -> str:
        return (
            f"Deterministic software-simulated FP32 additive numerical perturbation "
            f"(not a bit flip) across {len(self.targets)} parameter target(s)."
        )

    def generate_fault_plan(
        self,
        model: torch.nn.Module,
        *,
        model_id: str,
        model_sha256: str,
        plan_id: str = "plan-0",
    ) -> FaultPlan:
        self.validate_config()
        eligible = _eligible_fp32_params_map(model)
        for target in self.targets:
            if target.tensor_name not in eligible:
                raise ValueError(
                    f"Target tensor '{target.tensor_name}' is not an eligible torch.float32 "
                    "model parameter."
                )
            numel = eligible[target.tensor_name].numel()
            if target.flat_index >= numel:
                raise ValueError(
                    f"flat_index {target.flat_index} out of bounds for "
                    f"'{target.tensor_name}' (numel={numel})."
                )
        label: Literal["deterministic", "sampled", "no_fault"] = (
            "no_fault" if not self.targets else "deterministic"
        )
        return FaultPlan(
            plan_id=plan_id,
            fault_kind="additive_perturbation",
            model_id=model_id,
            model_sha256=model_sha256,
            seed=self.seed,
            sampling_label=label,
            description=self.describe_fault(),
            targets=list(self.targets),
        )
