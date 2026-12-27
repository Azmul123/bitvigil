"""Mitigation strategy interface and honest baseline implementations (Phase 6)."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import torch
from pydantic import BaseModel, ConfigDict, Field

from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged


def _state_nbytes(state_dict: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in state_dict.values())


class MitigationOverhead(BaseModel):
    """Measured resource overhead introduced by a mitigation strategy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unprotected_latency_ms_per_sample: float
    protected_latency_ms_per_sample: float
    latency_overhead_ratio: float | None  # (P - U) / U when U > 0
    extra_memory_bytes: int


class MitigationOutcome(BaseModel):
    """Result of applying a mitigation strategy to an isolated faulted model copy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mitigation_name: str
    faults_detected: int
    repair_attempted: bool
    model_sha256_after: str
    extra_memory_bytes: int
    notes: list[str] = Field(default_factory=list)


class MitigationResult(BaseModel):
    """Comparative clean vs. unprotected vs. protected evaluation record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mitigation_name: str
    baseline_accuracy: float
    unprotected_accuracy: float
    protected_accuracy: float
    recovery_fraction: float | None  # (P - U) / (B - U) when B != U
    baseline_non_finite_predictions: int
    unprotected_non_finite_predictions: int
    protected_non_finite_predictions: int
    faults_detected: int
    repair_attempted: bool
    overhead: MitigationOverhead
    limitations: list[str] = Field(default_factory=list)
    recommendation_note: str


class Mitigation(ABC):
    """Contract for fault-detection and mitigation strategies."""

    name: str

    @abstractmethod
    def prepare(self, clean_model: torch.nn.Module) -> None:
        """Capture any trusted reference state needed from the clean model."""

    @abstractmethod
    def apply_or_check(
        self, candidate_model: torch.nn.Module
    ) -> tuple[torch.nn.Module, MitigationOutcome]:
        """Inspect and optionally mitigate a disposable copy of the faulted model."""

    @abstractmethod
    def describe_limitations(self) -> list[str]:
        """Return explicit scientific limitations of this strategy."""


class ChecksumDetectionMitigation(Mitigation):
    """SHA-256 integrity detector. Detects changes but does NOT repair them."""

    name = "sha256_checksum_detection"

    def __init__(self) -> None:
        self._expected_sha256: str | None = None

    def prepare(self, clean_model: torch.nn.Module) -> None:
        self._expected_sha256 = compute_state_dict_sha256(clean_model.state_dict())

    def apply_or_check(
        self, candidate_model: torch.nn.Module
    ) -> tuple[torch.nn.Module, MitigationOutcome]:
        if self._expected_sha256 is None:
            raise RuntimeError("prepare() must be called before apply_or_check().")
        actual = compute_state_dict_sha256(candidate_model.state_dict())
        detected = 1 if actual != self._expected_sha256 else 0
        notes = (
            ["SHA-256 mismatch detected; checksum alone cannot reconstruct corrupted weights."]
            if detected
            else ["SHA-256 matches clean reference."]
        )
        return candidate_model, MitigationOutcome(
            mitigation_name=self.name,
            faults_detected=detected,
            repair_attempted=False,
            model_sha256_after=actual,
            extra_memory_bytes=64,  # 64 hex chars reference digest
            notes=notes,
        )

    def describe_limitations(self) -> list[str]:
        return [
            "Detects parameter changes only; a checksum does NOT repair corrupted values.",
            "Does not detect transient activation or runtime computation faults.",
            "Full-state hashing adds latency overhead if run frequently.",
        ]


class CheckpointRollbackMitigation(Mitigation):
    """Verifies SHA-256 and restores a trusted clean CPU checkpoint on mismatch."""

    name = "checkpoint_rollback"

    def __init__(self) -> None:
        self._expected_sha256: str | None = None
        self._snapshot: dict[str, torch.Tensor] | None = None
        self._snapshot_bytes: int = 0

    def prepare(self, clean_model: torch.nn.Module) -> None:
        self._snapshot = {k: v.detach().cpu().clone() for k, v in clean_model.state_dict().items()}
        self._snapshot_bytes = _state_nbytes(self._snapshot)
        self._expected_sha256 = compute_state_dict_sha256(self._snapshot)

    def apply_or_check(
        self, candidate_model: torch.nn.Module
    ) -> tuple[torch.nn.Module, MitigationOutcome]:
        if self._snapshot is None or self._expected_sha256 is None:
            raise RuntimeError("prepare() must be called before apply_or_check().")
        actual = compute_state_dict_sha256(candidate_model.state_dict())
        if actual != self._expected_sha256:
            restored = copy.deepcopy(candidate_model)
            restored.load_state_dict(
                {k: v.clone() for k, v in self._snapshot.items()},
                strict=True,
            )
            after_sha = verify_model_unchanged(restored, self._expected_sha256)
            return restored, MitigationOutcome(
                mitigation_name=self.name,
                faults_detected=1,
                repair_attempted=True,
                model_sha256_after=after_sha,
                extra_memory_bytes=self._snapshot_bytes,
                notes=["Mismatch detected; restored trusted clean CPU checkpoint."],
            )
        return candidate_model, MitigationOutcome(
            mitigation_name=self.name,
            faults_detected=0,
            repair_attempted=False,
            model_sha256_after=actual,
            extra_memory_bytes=self._snapshot_bytes,
            notes=["SHA-256 matches reference; no rollback required."],
        )

    def describe_limitations(self) -> list[str]:
        return [
            "Requires storing a full trusted backup copy of model weights in memory.",
            "Does not prevent a corrupted backup if the snapshot itself is exposed to faults.",
            "Does not protect against transient activation or runtime arithmetic faults.",
        ]


class FiniteValueClampMitigation(Mitigation):
    """Replaces non-finite or out-of-range FP32 parameters with bounded values."""

    name = "finite_value_clamp"

    def __init__(self, *, max_abs: float = 100.0) -> None:
        if max_abs <= 0:
            raise ValueError("max_abs must be positive.")
        self.max_abs = max_abs

    def prepare(self, clean_model: torch.nn.Module) -> None:
        _ = clean_model

    def apply_or_check(
        self, candidate_model: torch.nn.Module
    ) -> tuple[torch.nn.Module, MitigationOutcome]:
        mitigated = copy.deepcopy(candidate_model)
        detected = 0
        with torch.no_grad():
            for param in mitigated.parameters():
                if param.dtype != torch.float32:
                    continue
                bad_mask = (~torch.isfinite(param)) | (param.abs() > self.max_abs)
                count = int(bad_mask.sum().item())
                if count > 0:
                    detected += count
                    clamped = torch.where(
                        torch.isfinite(param),
                        param.clamp(-self.max_abs, self.max_abs),
                        torch.zeros_like(param),
                    )
                    param.copy_(clamped)
        after_sha = compute_state_dict_sha256(mitigated.state_dict())
        notes = (
            [
                f"Clamped/zeroed {detected} non-finite or out-of-range "
                f"(|w| > {self.max_abs}) value(s)."
            ]
            if detected
            else [f"All FP32 parameters finite and within [-{self.max_abs}, {self.max_abs}]."]
        )
        return mitigated, MitigationOutcome(
            mitigation_name=self.name,
            faults_detected=detected,
            repair_attempted=detected > 0,
            model_sha256_after=after_sha,
            extra_memory_bytes=0,
            notes=notes,
        )

    def describe_limitations(self) -> list[str]:
        return [
            "Only catches non-finite (NaN/Inf) or extreme-magnitude parameter values.",
            "Does NOT detect or repair semantically wrong values that stay within range.",
            "Clamping/zeroing alters the original weight rather than recovering its true value.",
        ]


class DualOutputConsistencyMitigation(Mitigation):
    """Conceptual DMR marker; executed via double-pass inference in benchmark."""

    name = "dual_output_consistency_check"

    def prepare(self, clean_model: torch.nn.Module) -> None:
        _ = clean_model

    def apply_or_check(
        self, candidate_model: torch.nn.Module
    ) -> tuple[torch.nn.Module, MitigationOutcome]:
        after_sha = compute_state_dict_sha256(candidate_model.state_dict())
        return candidate_model, MitigationOutcome(
            mitigation_name=self.name,
            faults_detected=0,
            repair_attempted=False,
            model_sha256_after=after_sha,
            extra_memory_bytes=0,
            notes=["Software double-pass check compares two forward runs on the same model."],
        )

    def describe_limitations(self) -> list[str]:
        return [
            "Approximately doubles inference latency (2x forward passes).",
            "Cannot detect persistent/static parameter faults: "
            "both runs agree on the wrong output.",
            "Agreement does not guarantee correctness under correlated failures.",
        ]
