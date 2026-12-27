"""Unit and scientific tests for WP-12.5 compact synthetic Transformer adapter."""

from __future__ import annotations

import pytest
import torch

from bitvigil.adapters import (
    CompactTransformerConfig,
    PyTorchTransformerAdapter,
    classify_transformer_parameter,
    make_synthetic_token_dataloader,
)
from bitvigil.faults import DeterministicBitFlipFaultModel, PlannedFault
from bitvigil.injection import inject_fault_plan
from bitvigil.metrics import evaluate_classification_model
from bitvigil.models import verify_model_unchanged


@pytest.mark.unit
def test_semantic_parameter_grouping_covers_all_transformer_components() -> None:
    cfg = CompactTransformerConfig(
        vocab_size=32,
        seq_len=8,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_classes=4,
        seed=7,
    )
    adapter = PyTorchTransformerAdapter(cfg)
    manifest = adapter.inspect_model()
    assert manifest.total_parameters < 50_000

    groups = adapter.group_parameters()
    for required_group in ("embedding", "attention_qkv", "attention_out", "ffn", "norm", "head"):
        assert required_group in groups, f"Missing group: {required_group}"
        assert len(groups[required_group]) > 0  # type: ignore[index]
    assert "other" not in groups

    summaries = adapter.summarize_component_groups()
    assert sum(s.parameter_count for s in summaries) == manifest.total_parameters

    # Spot-check classification rules
    assert classify_transformer_parameter("encoder.layers.0.self_attn.in_proj_weight") == (
        "attention_qkv"
    )
    assert classify_transformer_parameter("encoder.layers.0.self_attn.out_proj.weight") == (
        "attention_out"
    )
    assert classify_transformer_parameter("encoder.layers.0.linear1.weight") == "ffn"
    assert classify_transformer_parameter("encoder.layers.0.norm2.weight") == "norm"
    assert classify_transformer_parameter("token_embedding.weight") == "embedding"
    assert classify_transformer_parameter("pos_embedding") == "embedding"
    assert classify_transformer_parameter("head.weight") == "head"


@pytest.mark.unit
def test_transformer_config_validation_and_determinism() -> None:
    with pytest.raises(ValueError, match="divisible"):
        CompactTransformerConfig(d_model=30, nhead=4)

    cfg = CompactTransformerConfig(seed=123)
    a = PyTorchTransformerAdapter(cfg).inspect_model()
    b = PyTorchTransformerAdapter(cfg).inspect_model()
    assert a.model_sha256 == b.model_sha256

    c = PyTorchTransformerAdapter(CompactTransformerConfig(seed=124)).inspect_model()
    assert a.model_sha256 != c.model_sha256


@pytest.mark.scientific
def test_transformer_baseline_fault_injection_nonfinite_and_immutability() -> None:
    cfg = CompactTransformerConfig(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        num_classes=3,
        seed=42,
    )
    adapter = PyTorchTransformerAdapter(cfg)
    model = adapter.load_model()
    manifest = adapter.get_parameter_manifest()
    loader = make_synthetic_token_dataloader(
        num_samples=32,
        seq_len=cfg.seq_len,
        vocab_size=cfg.vocab_size,
        num_classes=cfg.num_classes,
        batch_size=8,
        seed=99,
    )

    clean_metrics = adapter.evaluate(loader, batch_size=8)
    assert clean_metrics.num_samples == 32
    assert clean_metrics.non_finite_prediction_count == 0
    adapter.verify_unchanged()

    # Inject exponent bit-flip into an attention QKV parameter on a clone
    qkv_tensor = adapter.group_parameters()["attention_qkv"][0]
    fault_model = DeterministicBitFlipFaultModel(
        targets=[
            PlannedFault(
                tensor_name=qkv_tensor,
                flat_index=0,
                fault_kind="bit_flip",
                bit_indices=[30],
            )
        ],
        seed=11,
    )
    plan = fault_model.generate_fault_plan(
        model,
        model_id=manifest.model_id,
        model_sha256=manifest.model_sha256,
        plan_id="trf_exp30",
    )
    faulted_model, events = inject_fault_plan(model, plan, trial_id="trf_exp30")
    assert len(events) == 1
    assert events[0].bit_fields == ["exponent"]

    # Evaluate faulted clone cleanly (handles any NaN/Inf without crashing)
    faulted_metrics = evaluate_classification_model(faulted_model, loader, batch_size=8)
    assert faulted_metrics.num_samples == 32

    # Force NaN in head weight on a separate clone to verify non-finite propagation tracking
    nan_clone = adapter.clone_model()
    with torch.no_grad():
        head_name = adapter.group_parameters()["head"][0]
        dict(nan_clone.named_parameters())[head_name].view(-1)[0] = float("nan")
    nan_metrics = evaluate_classification_model(nan_clone, loader, batch_size=8)
    assert nan_metrics.non_finite_prediction_count == 32
    assert nan_metrics.non_finite_loss_count == 32

    # Original model remains byte-for-byte intact
    verify_model_unchanged(model, manifest.model_sha256)
    adapter.verify_unchanged()

    # Cloning + restoring works cleanly
    assert adapter.get_model_identity()["model_sha256"] == manifest.model_sha256
    adapter.restore_original_state()
