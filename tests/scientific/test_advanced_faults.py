"""Scientific validation tests for burst bit flips and activation-fault hooks."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from bitvigil.faults import (
    FAULT_MECHANISM_ACTIVATION,
    ActivationFaultConfig,
    BurstBitFlipFaultModel,
    run_with_activation_faults,
)
from bitvigil.injection import inject_fault_plan
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged


@pytest.mark.scientific
def test_burst_bit_flip_consecutive_bits_and_bounds() -> None:
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)  # 0x3f800000
    sha = compute_state_dict_sha256(model.state_dict())

    plan = BurstBitFlipFaultModel(
        burst_length=4,
        start_bit=0,
        tensor_name="weight",
        flat_index=0,
        seed=1,
    ).generate_fault_plan(model, model_id="lin", model_sha256=sha)
    assert plan.targets[0].bit_indices == [0, 1, 2, 3]

    faulted, events = inject_fault_plan(model, plan, trial_id="burst-0")
    assert events[0].before_hex == "0x3f800000"
    assert events[0].after_hex == "0x3f80000f"
    assert faulted.weight.view(-1)[0].item() != 1.0
    verify_model_unchanged(model, sha)

    # Burst exceeding bit 31 must fail loudly
    with pytest.raises(ValueError, match="exceeds 32-bit FP32 boundary"):
        BurstBitFlipFaultModel(burst_length=4, start_bit=30).validate_config()


@pytest.mark.scientific
def test_activation_fault_hook_preserves_params_and_cleans_up() -> None:
    class _TwoStage(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = torch.nn.Linear(2, 2, bias=False)
            self.fc2 = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.fc1.weight.copy_(torch.eye(2))
                self.fc2.weight.copy_(torch.eye(2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.fc1(x))

    model = _TwoStage()
    sha = compute_state_dict_sha256(model.state_dict())
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    y = torch.tensor([0], dtype=torch.long)
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        TensorDataset(x, y), batch_size=1
    )

    # Flip bit 30 of fc1 output[0] (1.0 -> +Inf), strictly in activation space
    cfg = ActivationFaultConfig(
        target_module_name="fc1",
        flat_index=0,
        bit_indices=[30],
        only_call_index=0,
    )
    metrics, events = run_with_activation_faults(model, loader, [cfg], batch_size=1)
    assert len(events) == 1
    assert events[0].fault_mechanism == FAULT_MECHANISM_ACTIVATION
    assert events[0].after_class == "pos_inf"
    assert metrics.non_finite_prediction_count == 1
    # Source weights never touched AND hooks removed
    verify_model_unchanged(model, sha)
    assert len(model.fc1._forward_hooks) == 0

    # Clean forward pass after hook removal must produce finite original output again
    with torch.inference_mode():
        assert torch.allclose(model(x), x)
