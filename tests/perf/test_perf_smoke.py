"""Deterministic, hardware-independent performance sanity tests (`@pytest.mark.perf`).

These tests validate bounded execution and absence of pathological slowdowns or
memory blowups on tiny synthetic workloads — they make NO hardware-specific
latency or throughput claims.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import pytest

from bitvigil.adapters import (
    CompactTransformerConfig,
    PyTorchTransformerAdapter,
    make_synthetic_token_dataloader,
)
from bitvigil.campaigns import ActivationCampaignConfig, run_activation_campaign
from bitvigil.faults import inspect_fp32_bit_flip
from bitvigil.storage import verify_run_manifest, write_run_bundle


@pytest.mark.perf
def test_perf_fp32_inspection_batch_bounded() -> None:
    start = time.perf_counter()
    for i in range(500):
        info = inspect_fp32_bit_flip(1.25 + (i * 1e-3), i % 32)
        assert len(info.after_hex) == 10
    elapsed = time.perf_counter() - start
    # Generous hardware-independent ceiling (sanity check against accidental quadratic work).
    assert elapsed < 10.0


@pytest.mark.perf
def test_perf_manifest_verification_bounded(tmp_path: Path) -> None:
    run_dir = write_run_bundle(
        tmp_path / "perf-run",
        json_files={f"item_{i}.json": {"idx": i, "values": list(range(50))} for i in range(10)},
    )
    start = time.perf_counter()
    verified = verify_run_manifest(run_dir)
    elapsed = time.perf_counter() - start
    assert len(verified) == 10
    assert elapsed < 5.0


@pytest.mark.perf
def test_perf_compact_transformer_activation_campaign_memory_bounded() -> None:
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
    model = PyTorchTransformerAdapter(cfg).load_model()
    loader = make_synthetic_token_dataloader(
        num_samples=16, seq_len=6, vocab_size=24, num_classes=3, batch_size=8, seed=1
    )
    tracemalloc.start()
    try:
        res = run_activation_campaign(
            model,
            loader,
            ActivationCampaignConfig(
                campaign_id="perf-act",
                seed=7,
                num_trials=4,
                target_modules=["head"],
                bit_field="exponent",
                only_call_index=0,
                batch_size=8,
            ),
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.summary.completed_trials == 4
    # Generous ceiling for Python allocations on tiny <10K-param model (50 MiB).
    assert peak_bytes < 50 * 1024 * 1024
