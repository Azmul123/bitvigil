"""Ergonomic Python SDK wrappers over BitVigil Core (zero duplicated scientific logic)."""

from __future__ import annotations

from pathlib import Path

from bitvigil.campaigns import CampaignResult, run_campaign
from bitvigil.config import CampaignConfig
from bitvigil.gates import ReleaseGateReport, evaluate_release_gate
from bitvigil.mission import MissionProfile
from bitvigil.mitigation import MitigationResult
from bitvigil.reports import ReliabilityPassport, build_passport, export_passport
from bitvigil.utils import load_yaml_safe


class Experiment:
    """High-level wrapper around a validated CampaignConfig."""

    def __init__(self, config: CampaignConfig) -> None:
        self.config = config
        self._last_result: CampaignResult | None = None

    @classmethod
    def from_config(cls, config: CampaignConfig) -> Experiment:
        """Create an Experiment from a CampaignConfig object."""
        return cls(config)

    @classmethod
    def from_yaml(cls, path: Path) -> Experiment:
        """Load and validate an Experiment from a safe YAML file."""
        raw = load_yaml_safe(path)
        return cls(CampaignConfig.model_validate(raw))

    def run(self, *, output_dir: Path | None = None) -> CampaignResult:
        """Execute the underlying campaign and cache the latest result."""
        self._last_result = run_campaign(self.config, output_dir=output_dir)
        return self._last_result

    def evaluate_gate(self, profile: MissionProfile) -> ReleaseGateReport:
        """Evaluate the most recent campaign result against a MissionProfile."""
        if self._last_result is None:
            raise RuntimeError("Call run() before evaluate_gate().")
        return evaluate_release_gate(profile, self._last_result)

    def build_passport(
        self,
        *,
        mitigation_results: list[MitigationResult] | None = None,
        mission_profile: MissionProfile | None = None,
        gate_report: ReleaseGateReport | None = None,
        redact_paths: bool = False,
    ) -> ReliabilityPassport:
        """Build a ReliabilityPassport from the most recent campaign result."""
        if self._last_result is None:
            raise RuntimeError("Call run() before build_passport().")
        return build_passport(
            self._last_result,
            mitigation_results=mitigation_results,
            mission_profile=mission_profile,
            gate_report=gate_report,
            redact_paths=redact_paths,
        )

    def export_passport(
        self,
        output_dir: Path,
        *,
        export_pdf: bool = True,
        mitigation_results: list[MitigationResult] | None = None,
        mission_profile: MissionProfile | None = None,
        gate_report: ReleaseGateReport | None = None,
        redact_paths: bool = False,
    ) -> dict[str, Path]:
        """Build and export passport.json / optional passport.pdf / manifest."""
        passport = self.build_passport(
            mitigation_results=mitigation_results,
            mission_profile=mission_profile,
            gate_report=gate_report,
            redact_paths=redact_paths,
        )
        return export_passport(passport, output_dir, export_pdf=export_pdf)
