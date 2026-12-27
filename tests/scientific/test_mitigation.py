"""Scientific tests for Protection Lab strategies and honest limitation reporting."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from bitvigil.faults import DeterministicBitFlipFaultModel, PlannedFault
from bitvigil.mitigation import (
    CheckpointRollbackMitigation,
    ChecksumDetectionMitigation,
    DualOutputConsistencyMitigation,
    FiniteValueClampMitigation,
    benchmark_mitigation,
    compute_recovery_fraction,
)
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged


def _make_identity_classifier() -> tuple[
    torch.nn.Module, DataLoader[tuple[torch.Tensor, torch.Tensor]]
]:
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2, dtype=torch.float32))
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([0, 1], dtype=torch.long)
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        TensorDataset(x, y), batch_size=2
    )
    return model, loader


@pytest.mark.scientific
def test_checksum_detects_without_repairing_and_rollback_restores() -> None:
    model, loader = _make_identity_classifier()
    sha = compute_state_dict_sha256(model.state_dict())
    # Flip bit 30 of weight[0,0] (1.0 -> +Inf), destroying class-0 prediction
    plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="weight", flat_index=0, fault_kind="bit_flip", bit_indices=[30])]
    ).generate_fault_plan(model, model_id="id", model_sha256=sha)

    chk = benchmark_mitigation(model, plan, loader, ChecksumDetectionMitigation(), batch_size=2)
    assert chk.faults_detected == 1
    assert chk.repair_attempted is False
    assert chk.recovery_fraction == 0.0
    assert chk.protected_accuracy == chk.unprotected_accuracy
    assert any("does NOT repair" in lim for lim in chk.limitations)

    rb = benchmark_mitigation(model, plan, loader, CheckpointRollbackMitigation(), batch_size=2)
    assert rb.faults_detected == 1
    assert rb.repair_attempted is True
    assert rb.protected_accuracy == rb.baseline_accuracy == 1.0
    assert rb.recovery_fraction == 1.0
    assert rb.overhead.extra_memory_bytes == 16  # 4 fp32 params * 4 bytes

    verify_model_unchanged(model, sha)


@pytest.mark.scientific
def test_finite_clamp_catches_inf_but_misses_small_sign_error() -> None:
    model, loader = _make_identity_classifier()
    sha = compute_state_dict_sha256(model.state_dict())

    inf_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="weight", flat_index=0, fault_kind="bit_flip", bit_indices=[30])]
    ).generate_fault_plan(model, model_id="id", model_sha256=sha)
    clamp_inf = benchmark_mitigation(
        model, inf_plan, loader, FiniteValueClampMitigation(max_abs=10.0), batch_size=2
    )
    assert clamp_inf.unprotected_non_finite_predictions == 2
    assert clamp_inf.protected_non_finite_predictions == 0
    assert clamp_inf.faults_detected == 1

    # Sign flip (1.0 -> -1.0) stays within [-10, 10] — clamp must miss it honestly
    sign_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="weight", flat_index=0, fault_kind="bit_flip", bit_indices=[31])]
    ).generate_fault_plan(model, model_id="id", model_sha256=sha)
    clamp_sign = benchmark_mitigation(
        model, sign_plan, loader, FiniteValueClampMitigation(max_abs=10.0), batch_size=2
    )
    assert clamp_sign.faults_detected == 0
    assert clamp_sign.repair_attempted is False
    assert clamp_sign.protected_accuracy == clamp_sign.unprotected_accuracy
    verify_model_unchanged(model, sha)


@pytest.mark.scientific
def test_dual_output_check_shows_correlated_fault_limitation() -> None:
    model, loader = _make_identity_classifier()
    sha = compute_state_dict_sha256(model.state_dict())
    sign_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="weight", flat_index=0, fault_kind="bit_flip", bit_indices=[31])]
    ).generate_fault_plan(model, model_id="id", model_sha256=sha)
    dmr = benchmark_mitigation(
        model, sign_plan, loader, DualOutputConsistencyMitigation(), batch_size=2
    )
    assert dmr.faults_detected == 0  # both runs agree on wrong static-fault output
    assert any("static parameter faults" in lim for lim in dmr.limitations)
    assert compute_recovery_fraction(0.8, 0.8, 0.8) is None
    verify_model_unchanged(model, sha)
