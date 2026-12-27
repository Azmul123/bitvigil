"""Validated configuration schemas for BitVigil."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from bitvigil.config.baseline import BaselineConfig, BaselineRunResult

if TYPE_CHECKING:
    from bitvigil.config.campaign import CampaignConfig
    from bitvigil.config.fault import FaultTrialConfig

__all__ = ["BaselineConfig", "BaselineRunResult", "CampaignConfig", "FaultTrialConfig"]


def __getattr__(name: str) -> Any:
    if name == "FaultTrialConfig":
        from bitvigil.config.fault import FaultTrialConfig

        return FaultTrialConfig
    if name == "CampaignConfig":
        from bitvigil.config.campaign import CampaignConfig

        return CampaignConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
