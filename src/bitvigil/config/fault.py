"""Validated single-trial fault experiment configuration (Phase 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bitvigil.config.baseline import BaselineConfig
from bitvigil.faults.models import BitFieldFilter, FaultKind, PlannedFault


class FaultTrialConfig(BaseModel):
    """Strict configuration for one deterministic or seeded FP32 fault trial."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    trial_id: str = "fault-trial-0"
    baseline: BaselineConfig
    mode: Literal["deterministic_bit_flip", "random_bit_flip", "additive_perturbation", "no_fault"]
    fault_kind: FaultKind = "bit_flip"
    targets: list[PlannedFault] = Field(default_factory=list)
    seed: int = 42
    num_values: int = Field(default=1, ge=0)
    bits_per_value: int = Field(default=1, ge=1, le=32)
    target_tensors: list[str] | None = None
    bit_field: BitFieldFilter = "any"
    saved_plan_path: Path | None = None

    @model_validator(mode="after")
    def _validate_mode(self) -> FaultTrialConfig:
        if self.mode == "deterministic_bit_flip":
            if self.fault_kind != "bit_flip":
                raise ValueError("deterministic_bit_flip requires fault_kind='bit_flip'.")
            if not self.targets:
                raise ValueError("deterministic_bit_flip requires at least one target.")
        elif self.mode == "additive_perturbation":
            if self.fault_kind != "additive_perturbation":
                raise ValueError(
                    "additive_perturbation requires fault_kind='additive_perturbation'."
                )
            if not self.targets:
                raise ValueError("additive_perturbation requires at least one target.")
        elif self.mode == "no_fault" and self.targets:
            raise ValueError("no_fault mode cannot specify targets.")
        return self
