"""Scientific tests for WP-12.6 held-out selective protection and activation campaigns."""

from __future__ import annotations

import pytest
import torch

from bitvigil.adapters import (
    CompactTransformerConfig,
    PyTorchTransformerAdapter,
    make_synthetic_token_dataloader,
)
from bitvigil.campaigns import (
    ActivationCampaignConfig,
    replay_activation_trial,
    run_activation_campaign,
)
from bitvigil.faults import FAULT_MECHANISM_ACTIVATION, FAULT_MECHANISM_PARAM
from bitvigil.mitigation import (
    HeldOutSelectiveProtectionConfig,
    SelectiveCheckpointMitigation,
    run_heldout_selective_protection,
)
from bitvigil.models import verify_model_unchanged


def _make_small_transformer() -> tuple[PyTorchTransformerAdapter, torch.nn.Module, str]:
    cfg = CompactTransformerConfig(
        vocab_size=24,
        seq_len=6,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        num_classes=3,
        seed=42,
    )
    adapter = PyTorchTransformerAdapter(cfg)
    model = adapter.load_model()
    manifest = adapter.inspect_model()
    return adapter, model, manifest.model_sha256


@pytest.mark.scientific
def test_heldout_selective_protection_blocks_leakage_and_measures_overhead() -> None:
    with pytest.raises(ValueError, match="leakage"):
        HeldOutSelectiveProtectionConfig(discovery_seed=7, heldout_seed=7)

    _, model, clean_sha = _make_small_transformer()
    disc_loader = make_synthetic_token_dataloader(
        num_samples=24, seq_len=6, vocab_size=24, num_classes=3, batch_size=8, seed=101
    )
    held_loader = make_synthetic_token_dataloader(
        num_samples=24, seq_len=6, vocab_size=24, num_classes=3, batch_size=8, seed=202
    )
    cfg = HeldOutSelectiveProtectionConfig(
        experiment_id="sel-test",
        discovery_seed=11,
        heldout_seed=99,
        discovery_trials=6,
        heldout_trials=6,
        top_k=2,
        bit_field="exponent",
        batch_size=8,
    )
    report = run_heldout_selective_protection(
        model,
        disc_loader,
        held_loader,
        cfg,
        model_id="compact_trf",
    )

    assert report.fault_mechanism == FAULT_MECHANISM_PARAM
    assert report.selection_basis == "discovery_phase_only"
    assert report.original_model_unchanged is True
    assert len(report.protected_tensors) == 2
    assert report.selective_memory_bytes < report.full_model_memory_bytes
    assert 0.0 < report.memory_savings_ratio < 1.0
    assert len(report.heldout_trials) == 6
    assert report.config.discovery_seed != report.config.heldout_seed
    # Every held-out trial touching a protected tensor must be detected by selective rollback.
    for row in report.heldout_trials:
        if row.target_in_protected_set:
            assert row.selective_faults_detected >= 1
            assert row.selective_accuracy == row.baseline_accuracy
            assert row.selective_non_finite_preds == 0
        else:
            assert row.selective_faults_detected == 0
    assert any("does NOT guarantee" in w for w in report.warnings)
    verify_model_unchanged(model, clean_sha)


@pytest.mark.unit
def test_selective_checkpoint_rejects_unknown_tensors_and_restores_only_protected() -> None:
    _, model, clean_sha = _make_small_transformer()
    param_names = [name for name, _ in model.named_parameters()]
    with pytest.raises(ValueError, match="not found"):
        SelectiveCheckpointMitigation(["nonexistent.weight"]).prepare(model)

    strat = SelectiveCheckpointMitigation([param_names[0]])
    strat.prepare(model)

    import copy

    faulted = copy.deepcopy(model)
    with torch.no_grad():
        dict(faulted.named_parameters())[param_names[0]].view(-1)[0] = 1234.0
        dict(faulted.named_parameters())[param_names[1]].view(-1)[0] = -999.0

    restored, outcome = strat.apply_or_check(faulted)
    assert outcome.faults_detected == 1
    assert outcome.repair_attempted is True
    assert float(dict(restored.named_parameters())[param_names[0]].view(-1)[0].item()) == float(
        dict(model.named_parameters())[param_names[0]].view(-1)[0].item()
    )
    # Unprotected tensor stays modified — honest limitation!
    assert float(dict(restored.named_parameters())[param_names[1]].view(-1)[0].item()) == -999.0
    verify_model_unchanged(model, clean_sha)


@pytest.mark.scientific
def test_activation_campaign_reproducible_replay_and_hook_cleanup() -> None:
    _, model, clean_sha = _make_small_transformer()
    loader = make_synthetic_token_dataloader(
        num_samples=24, seq_len=6, vocab_size=24, num_classes=3, batch_size=8, seed=55
    )
    cfg = ActivationCampaignConfig(
        campaign_id="act-smoke",
        seed=77,
        num_trials=6,
        target_modules=["final_norm", "head"],
        bit_field="exponent",
        bits_per_trial=1,
        only_call_index=0,
        batch_size=8,
    )
    res = run_activation_campaign(model, loader, cfg, model_id="compact_trf")

    assert res.fault_mechanism == FAULT_MECHANISM_ACTIVATION
    assert res.summary.completed_trials == 6
    assert res.original_model_unchanged is True
    assert all(len(t.events) == 1 for t in res.trials)
    assert all(t.events[0].fault_mechanism == FAULT_MECHANISM_ACTIVATION for t in res.trials)
    assert any("activation faults only" in w.lower() for w in res.summary.warnings)
    assert not any("parameter faults" in w.lower() for w in res.summary.warnings)

    # Exact deterministic replay of trial 3
    replayed = replay_activation_trial(model, loader, cfg, trial_index=3)
    orig = res.trials[3]
    assert replayed.seed == orig.seed
    assert replayed.module_name == orig.module_name
    assert replayed.flat_index == orig.flat_index
    assert replayed.bit_indices == orig.bit_indices
    assert replayed.events[0].before_hex == orig.events[0].before_hex
    assert replayed.events[0].after_hex == orig.events[0].after_hex
    assert replayed.faulted_accuracy == orig.faulted_accuracy

    # Ensure zero leaked forward hooks remain on any submodule
    for _name, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0
    verify_model_unchanged(model, clean_sha)
