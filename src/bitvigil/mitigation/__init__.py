"""Protection & Mitigation Lab strategies and comparative benchmarking."""

from bitvigil.mitigation.benchmark import benchmark_mitigation, compute_recovery_fraction
from bitvigil.mitigation.selective import (
    DiscoveryTensorRanking,
    HeldOutProtectionTrialRecord,
    HeldOutSelectiveProtectionConfig,
    HeldOutSelectiveProtectionReport,
    SelectiveCheckpointMitigation,
    run_heldout_selective_protection,
)
from bitvigil.mitigation.strategies import (
    CheckpointRollbackMitigation,
    ChecksumDetectionMitigation,
    DualOutputConsistencyMitigation,
    FiniteValueClampMitigation,
    Mitigation,
    MitigationOutcome,
    MitigationOverhead,
    MitigationResult,
)

__all__ = [
    "CheckpointRollbackMitigation",
    "ChecksumDetectionMitigation",
    "DiscoveryTensorRanking",
    "DualOutputConsistencyMitigation",
    "FiniteValueClampMitigation",
    "HeldOutProtectionTrialRecord",
    "HeldOutSelectiveProtectionConfig",
    "HeldOutSelectiveProtectionReport",
    "Mitigation",
    "MitigationOutcome",
    "MitigationOverhead",
    "MitigationResult",
    "SelectiveCheckpointMitigation",
    "benchmark_mitigation",
    "compute_recovery_fraction",
    "run_heldout_selective_protection",
]
