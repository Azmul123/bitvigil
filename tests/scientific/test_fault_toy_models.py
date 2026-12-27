"""Scientific validation tests using small deterministic toy models."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from bitvigil.faults import (
    AdditivePerturbationFaultModel,
    DeterministicBitFlipFaultModel,
    PlannedFault,
    RandomBitFlipFaultModel,
    float32_to_uint32,
    format_hex_bits,
)
from bitvigil.injection import (
    FaultInjectionError,
    get_eligible_fp32_parameters,
    inject_fault_plan,
)
from bitvigil.models import compute_state_dict_sha256, verify_model_unchanged
from bitvigil.utils import dump_json_strict


class _ScalarLinear(torch.nn.Module):
    """Exact analytic toy model: y = w * x + b."""

    def __init__(self, w: float = 1.0, b: float = 0.5) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([w], dtype=torch.float32))
        self.b = torch.nn.Parameter(torch.tensor([b], dtype=torch.float32))
        # Non-FP32 buffer mimicking BatchNorm.num_batches_tracked (must be excluded).
        self.register_buffer("step_counter", torch.tensor(7, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w * x + self.b


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


@pytest.mark.scientific
def test_analytic_sign_exponent_fraction_and_perturbation() -> None:
    model = _ScalarLinear(w=1.0, b=0.5)
    sha = compute_state_dict_sha256(model.state_dict())
    x = torch.tensor([2.0], dtype=torch.float32)
    assert model(x).item() == pytest.approx(2.5)

    # 1. Sign flip on w (bit 31): w=1.0 -> -1.0, y = -1.0*2.0 + 0.5 = -1.5
    sign_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[31])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="sign")
    faulted_sign, ev_sign = inject_fault_plan(model, sign_plan, trial_id="t-sign")
    assert faulted_sign(x).item() == pytest.approx(-1.5)
    assert ev_sign[0].before_hex == "0x3f800000"
    assert ev_sign[0].after_hex == "0xbf800000"
    assert ev_sign[0].bit_fields == ["sign"]
    verify_model_unchanged(model, sha)

    # 2. Exponent LSB flip on w (bit 23): w=1.0 -> 0.5, y = 0.5*2.0 + 0.5 = 1.5
    exp_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[23])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="exp")
    faulted_exp, ev_exp = inject_fault_plan(model, exp_plan, trial_id="t-exp")
    assert faulted_exp(x).item() == pytest.approx(1.5)
    assert ev_exp[0].bit_fields == ["exponent"]

    # 3. Exponent MSB flip on w (bit 30): w=1.0 -> +Inf (non-finite, no crash, strict JSON)
    inf_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[30])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="inf")
    faulted_inf, ev_inf = inject_fault_plan(model, inf_plan, trial_id="t-inf")
    assert math.isinf(faulted_inf(x).item())
    assert ev_inf[0].after_class == "pos_inf"
    assert ev_inf[0].is_after_finite is False
    assert ev_inf[0].after_value is None
    json.loads(
        dump_json_strict([e.model_dump(mode="json") for e in ev_inf]),
        parse_constant=_reject_constant,
    )

    # 4. Fraction LSB flip on w (bit 0): w=1.0 -> 1.0 + 2^-23
    frac_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[0])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="frac")
    faulted_frac, ev_frac = inject_fault_plan(model, frac_plan, trial_id="t-frac")
    assert faulted_frac(x).item() == pytest.approx((1.0 + 2**-23) * 2.0 + 0.5, abs=1e-6)
    assert ev_frac[0].bit_fields == ["fraction"]

    # 5. Multi-bit flip on w (bits 31 and 23): w=1.0 -> -0.5, y = -0.5*2.0 + 0.5 = -0.5
    multi_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[31, 23])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="multi")
    faulted_multi, ev_multi = inject_fault_plan(model, multi_plan, trial_id="t-multi")
    assert faulted_multi(x).item() == pytest.approx(-0.5)
    assert ev_multi[0].bit_indices == [31, 23]

    # 6. Additive numerical perturbation (distinct from bit flips)
    pert_plan = AdditivePerturbationFaultModel(
        [
            PlannedFault(
                tensor_name="b",
                flat_index=0,
                fault_kind="additive_perturbation",
                perturbation_delta=2.5,
            )
        ]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="pert")
    faulted_pert, ev_pert = inject_fault_plan(model, pert_plan, trial_id="t-pert")
    assert faulted_pert(x).item() == pytest.approx(5.0)
    assert ev_pert[0].fault_kind == "additive_perturbation"
    assert ev_pert[0].perturbation_delta == 2.5
    assert ev_pert[0].bit_indices == []

    # Original model untouched after all 6 injections
    verify_model_unchanged(model, sha)


@pytest.mark.scientific
def test_empty_plan_identity_and_int64_buffer_exclusion() -> None:
    model = _ScalarLinear(w=1.5, b=-0.25)
    sha = compute_state_dict_sha256(model.state_dict())

    eligible = get_eligible_fp32_parameters(model)
    assert set(eligible.keys()) == {"w", "b"}
    assert "step_counter" not in eligible

    # Attempting to target the int64 buffer must fail loudly
    with pytest.raises(ValueError, match=r"not an eligible torch\.float32 model parameter"):
        DeterministicBitFlipFaultModel(
            [
                PlannedFault(
                    tensor_name="step_counter",
                    flat_index=0,
                    fault_kind="bit_flip",
                    bit_indices=[0],
                )
            ]
        ).generate_fault_plan(model, model_id="scalar", model_sha256=sha)

    # Empty plan produces exact identity
    empty_plan = DeterministicBitFlipFaultModel([]).generate_fault_plan(
        model, model_id="scalar", model_sha256=sha, plan_id="empty"
    )
    assert empty_plan.sampling_label == "no_fault"
    clone, events = inject_fault_plan(model, empty_plan, trial_id="no-fault")
    assert events == []
    assert compute_state_dict_sha256(clone.state_dict()) == sha
    verify_model_unchanged(model, sha)


@pytest.mark.scientific
def test_invalid_targets_and_mismatched_sha_fail_loudly_without_mutation() -> None:
    model = _ScalarLinear(w=1.0, b=0.5)
    sha = compute_state_dict_sha256(model.state_dict())

    # Out-of-bounds flat index must fail cleanly
    with pytest.raises(ValueError, match="out of bounds"):
        DeterministicBitFlipFaultModel(
            [PlannedFault(tensor_name="w", flat_index=5, fault_kind="bit_flip", bit_indices=[0])]
        ).generate_fault_plan(model, model_id="scalar", model_sha256=sha)

    # Stale/wrong model_sha256 in FaultPlan must be rejected before cloning
    good_plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[31])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256="0" * 64)
    with pytest.raises(FaultInjectionError, match="Model SHA-256 mismatch"):
        inject_fault_plan(model, good_plan)

    verify_model_unchanged(model, sha)


@pytest.mark.scientific
def test_seeded_random_plan_is_reproducible_and_respects_layer_and_field_filters() -> None:
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(8, 6),
        torch.nn.ReLU(),
        torch.nn.Linear(6, 4),
    )
    sha = compute_state_dict_sha256(net.state_dict())

    fm_a = RandomBitFlipFaultModel(
        seed=99,
        num_values=3,
        bits_per_value=2,
        target_tensors=["0.weight"],
        bit_field="exponent",
    )
    fm_b = RandomBitFlipFaultModel(
        seed=99,
        num_values=3,
        bits_per_value=2,
        target_tensors=["0.weight"],
        bit_field="exponent",
    )
    plan_a = fm_a.generate_fault_plan(net, model_id="mlp", model_sha256=sha, plan_id="r1")
    plan_b = fm_b.generate_fault_plan(net, model_id="mlp", model_sha256=sha, plan_id="r1")
    assert plan_a == plan_b
    assert all(t.tensor_name == "0.weight" for t in plan_a.targets)
    assert all(23 <= b <= 30 for t in plan_a.targets for b in t.bit_indices)

    faulted_a, events_a = inject_fault_plan(net, plan_a, trial_id="r1")
    faulted_b, events_b = inject_fault_plan(net, plan_b, trial_id="r1")
    assert compute_state_dict_sha256(faulted_a.state_dict()) == compute_state_dict_sha256(
        faulted_b.state_dict()
    )
    # Layer 2 must be untouched
    assert torch.equal(faulted_a[2].weight, net[2].weight)
    assert [e.after_hex for e in events_a] == [e.after_hex for e in events_b]
    # Check readback matches exact hex
    first_t = plan_a.targets[0]
    actual_bits = float32_to_uint32(float(faulted_a[0].weight.view(-1)[first_t.flat_index].item()))
    assert format_hex_bits(actual_bits) == events_a[0].after_hex
    verify_model_unchanged(net, sha)


@pytest.mark.scientific
def test_plan_file_roundtrip_and_strict_json(tmp_path: Path) -> None:
    model = _ScalarLinear(w=1.0, b=0.5)
    sha = compute_state_dict_sha256(model.state_dict())
    plan = DeterministicBitFlipFaultModel(
        [PlannedFault(tensor_name="w", flat_index=0, fault_kind="bit_flip", bit_indices=[30, 0])]
    ).generate_fault_plan(model, model_id="scalar", model_sha256=sha, plan_id="nan-case")

    path = tmp_path / "plan.json"
    path.write_text(dump_json_strict(plan.model_dump(mode="json")), encoding="utf-8")
    _, events = inject_fault_plan(model, plan, trial_id="nan-trial")
    assert events[0].after_hex == "0x7f800001"  # exact sNaN payload preserved
    assert events[0].after_class == "nan"
    assert events[0].is_after_finite is False
    assert events[0].after_value is None
    verify_model_unchanged(model, sha)
