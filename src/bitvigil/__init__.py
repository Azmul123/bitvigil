"""BitVigil: Mission-Aware AI Reliability and Adaptive Fault Tolerance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0.dev0"

if TYPE_CHECKING:
    from bitvigil.campaigns import run_campaign
    from bitvigil.config import BaselineConfig, CampaignConfig
    from bitvigil.gates import evaluate_release_gate
    from bitvigil.mission import MissionProfile
    from bitvigil.reports import build_passport, export_passport
    from bitvigil.sdk import Experiment

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BaselineConfig": ("bitvigil.config", "BaselineConfig"),
    "CampaignConfig": ("bitvigil.config", "CampaignConfig"),
    "Experiment": ("bitvigil.sdk", "Experiment"),
    "MissionProfile": ("bitvigil.mission", "MissionProfile"),
    "build_passport": ("bitvigil.reports", "build_passport"),
    "evaluate_release_gate": ("bitvigil.gates", "evaluate_release_gate"),
    "export_passport": ("bitvigil.reports", "export_passport"),
    "run_campaign": ("bitvigil.campaigns", "run_campaign"),
}

__all__ = [
    "BaselineConfig",
    "CampaignConfig",
    "Experiment",
    "MissionProfile",
    "__version__",
    "build_passport",
    "evaluate_release_gate",
    "export_passport",
    "run_campaign",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
