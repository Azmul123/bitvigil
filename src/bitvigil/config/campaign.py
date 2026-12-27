"""Validated configuration schema for Phase 4 multi-trial fault campaigns."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bitvigil.config.baseline import BaselineConfig
from bitvigil.faults.models import BitFieldFilter

CampaignStrategy = Literal[
    "uniform_random",
    "layer_restricted",
    "stratified_by_layer",
    "no_fault",
]


class CampaignConfig(BaseModel):
    """Strict bounded configuration for a reproducible multi-trial FP32 campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    campaign_id: str = "campaign-0"
    baseline: BaselineConfig
    strategy: CampaignStrategy = "uniform_random"
    num_trials: int = Field(default=10, ge=1, le=500)
    values_per_trial: int = Field(default=1, ge=1, le=100)
    bits_per_value: int = Field(default=1, ge=1, le=32)
    bit_field: BitFieldFilter = "any"
    target_tensors: list[str] | None = None
    degradation_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    seed: int = Field(default=42, ge=0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_resamples: int = Field(default=1000, ge=0, le=10000)

    @model_validator(mode="after")
    def _validate_strategy(self) -> CampaignConfig:
        if self.strategy == "layer_restricted" and not self.target_tensors:
            raise ValueError(
                "target_tensors must contain at least one parameter name for "
                "strategy='layer_restricted'."
            )
        if self.strategy == "stratified_by_layer" and not self.target_tensors:
            raise ValueError(
                "target_tensors must contain at least one parameter name for "
                "strategy='stratified_by_layer'."
            )
        if self.strategy == "no_fault" and self.target_tensors:
            raise ValueError("strategy='no_fault' cannot specify target_tensors.")
        return self
