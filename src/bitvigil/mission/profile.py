"""User-defined Mission-Aware reliability profiles (not official safety standards)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class MissionProfile(BaseModel):
    """Declared acceptance thresholds and minimum evidence rules for one evaluation context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    profile_id: str
    name: str
    intended_application: str
    description: str = ""
    min_baseline_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    max_mean_degradation: float | None = Field(default=None, ge=0.0, le=1.0)
    max_failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    max_wilson_upper_bound: float | None = Field(default=None, ge=0.0, le=1.0)
    max_non_finite_trials: int | None = Field(default=None, ge=0)
    min_completed_trials: int = Field(default=1, ge=1)
    require_model_unchanged: bool = True
    excluded_scenarios: list[str] = Field(
        default_factory=lambda: [
            "Physical DRAM/SRAM/register radiation or hardware faults",
            "Clinical, aerospace, automotive, or industrial safety certification",
            "Untested architectures, datasets, quantization schemes, or bit positions",
        ]
    )
