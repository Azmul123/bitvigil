"""Unit tests for tensor manifests, SHA-256 verification, and safe weight loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bitvigil.models import (
    ModelIntegrityError,
    UnsupportedModelFormatError,
    build_model_manifest,
    compute_state_dict_sha256,
    safe_load_state_dict,
    safe_save_state_dict_safetensors,
    verify_model_unchanged,
)


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(4, 3),
        torch.nn.ReLU(),
        torch.nn.Linear(3, 2),
    )


@pytest.mark.unit
def test_state_dict_sha256_is_deterministic_and_detects_single_bit_change() -> None:
    model = _tiny_model()
    digest_a = compute_state_dict_sha256(model.state_dict())
    digest_b = compute_state_dict_sha256(model.state_dict())
    assert digest_a == digest_b
    assert verify_model_unchanged(model, digest_a) == digest_a

    # Flip a single LSB in one FP32 weight on a copy and verify checksum catches it.
    mutated = _tiny_model()
    with torch.no_grad():
        weight = mutated[0].weight
        assert isinstance(weight, torch.Tensor)
        bits = weight.view(torch.int32)
        bits[0, 0] = bits[0, 0] ^ 1

    with pytest.raises(ModelIntegrityError, match="Model integrity check failed"):
        verify_model_unchanged(mutated, digest_a)


@pytest.mark.unit
def test_build_model_manifest_reports_expected_counts_and_does_not_mutate() -> None:
    model = _tiny_model()
    before = compute_state_dict_sha256(model.state_dict())
    manifest = build_model_manifest(
        model,
        model_id="tiny-mlp",
        architecture="Sequential",
        weights_source="synthetic",
        num_classes=2,
    )
    assert manifest.total_parameters == (4 * 3 + 3 + 3 * 2 + 2)
    assert manifest.dtypes == ["torch.float32"]
    assert manifest.model_sha256 == before
    assert len(manifest.tensors) == 4
    verify_model_unchanged(model, before)


@pytest.mark.unit
def test_safe_load_state_dict_roundtrip_safetensors(tmp_path: Path) -> None:
    model = _tiny_model()
    target = tmp_path / "weights.safetensors"
    safe_save_state_dict_safetensors(model.state_dict(), target)
    loaded = safe_load_state_dict(target)
    assert compute_state_dict_sha256(loaded) == compute_state_dict_sha256(model.state_dict())


@pytest.mark.unit
def test_safe_load_state_dict_allows_weights_only_pt(tmp_path: Path) -> None:
    model = _tiny_model()
    target = tmp_path / "weights.pt"
    torch.save(model.state_dict(), target)
    loaded = safe_load_state_dict(target)
    assert compute_state_dict_sha256(loaded) == compute_state_dict_sha256(model.state_dict())


@pytest.mark.unit
def test_safe_load_state_dict_rejects_bad_extension_and_non_state_dict(tmp_path: Path) -> None:
    bad_ext = tmp_path / "model.pkl"
    bad_ext.write_bytes(b"not a model")
    with pytest.raises(UnsupportedModelFormatError, match="Unsupported model file extension"):
        safe_load_state_dict(bad_ext)

    bad_pt = tmp_path / "model_obj.pt"
    torch.save("not-a-state-dict", bad_pt)
    with pytest.raises(UnsupportedModelFormatError, match="Expected a dict"):
        safe_load_state_dict(bad_pt)


@pytest.mark.unit
def test_safe_load_state_dict_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        safe_load_state_dict(tmp_path / "missing.safetensors")
