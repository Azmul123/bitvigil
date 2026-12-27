"""Unit tests for modular model and dataset adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from bitvigil.adapters import (
    ImageFolderSynsetDatasetAdapter,
    PyTorchCNNAdapter,
    SyntheticClassificationDatasetAdapter,
    imagenet_eval_transform,
)
from bitvigil.models import get_pretrained_model_spec, verify_model_unchanged


def _write_rgb_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path)


@pytest.mark.unit
def test_mobilenet_v3_small_spec_and_adapter_metadata() -> None:
    spec = get_pretrained_model_spec("mobilenet_v3_small")
    assert spec.num_classes == 1000
    assert spec.default_dtype == "float32"
    assert spec.approx_weights_mb > 0

    adapter = PyTorchCNNAdapter(model_name="mobilenet_v3_small", weights_source="none", seed=7)
    manifest = adapter.inspect_model()
    assert manifest.model_id == "mobilenet_v3_small"
    assert manifest.architecture == "MobileNetV3"
    assert manifest.num_classes == 1000
    assert manifest.total_parameters > 2_000_000
    assert "torch.float32" in manifest.dtypes


@pytest.mark.unit
def test_unknown_model_and_missing_local_path_fail_cleanly() -> None:
    with pytest.raises(ValueError, match="weights_path is required"):
        PyTorchCNNAdapter(model_name="mobilenet_v3_small", weights_source="local")

    adapter = PyTorchCNNAdapter(model_name="nonexistent_net", weights_source="none")
    with pytest.raises(ValueError, match="Unsupported model"):
        adapter.load_model()


@pytest.mark.unit
def test_clone_model_is_isolated_from_original() -> None:
    tiny = torch.nn.Linear(4, 2)
    adapter = PyTorchCNNAdapter(custom_model=tiny, weights_source="none", num_classes=2)
    original = adapter.load_model()
    manifest = adapter.inspect_model()
    cloned = adapter.clone_model()

    with torch.no_grad():
        for p in cloned.parameters():
            p.add_(1.0)

    verify_model_unchanged(original, manifest.model_sha256)


@pytest.mark.unit
def test_preprocessing_manifest_is_reproducible() -> None:
    _, m1 = imagenet_eval_transform("mobilenet_v3_small")
    _, m2 = imagenet_eval_transform("mobilenet_v3_small")
    assert m1 == m2
    assert m1["crop_size"] == 224
    assert m1["resize_size"] == 256


@pytest.mark.unit
def test_synthetic_dataset_adapter_is_deterministic() -> None:
    ds_a = SyntheticClassificationDatasetAdapter(num_samples=8, num_classes=10, seed=123)
    ds_b = SyntheticClassificationDatasetAdapter(num_samples=8, num_classes=10, seed=123)
    assert ds_a.get_dataset_identity().dataset_sha256 == ds_b.get_dataset_identity().dataset_sha256


@pytest.mark.unit
def test_imagefolder_synset_adapter_maps_and_rejects_unmapped(tmp_path: Path) -> None:
    root = tmp_path / "val"
    _write_rgb_png(root / "n01440764" / "a.png", (10, 20, 30))
    _write_rgb_png(root / "n02102040" / "b.png", (40, 50, 60))

    label_map_file = tmp_path / "map.json"
    label_map_file.write_text(
        json.dumps({"n01440764": 0, "n02102040": 217}),
        encoding="utf-8",
    )

    adapter = ImageFolderSynsetDatasetAdapter.from_label_map_file(
        root=root,
        label_map_path=label_map_file,
        model_name="mobilenet_v3_small",
        batch_size=2,
        seed=42,
    )
    adapter.validate_dataset()
    manifest = adapter.get_dataset_identity()
    assert manifest.sample_count == 2
    assert manifest.class_mapping == {"n01440764": 0, "n02102040": 217}

    batch_x, batch_y = next(iter(adapter.load_dataset()))
    assert tuple(batch_x.shape) == (2, 3, 224, 224)
    assert batch_y.tolist() == [0, 217]

    # Adding an unmapped folder (like CIFAR-10 "airplane") must fail loudly.
    _write_rgb_png(root / "airplane" / "c.png", (1, 2, 3))
    bad_adapter = ImageFolderSynsetDatasetAdapter.from_label_map_file(
        root=root,
        label_map_path=label_map_file,
        model_name="mobilenet_v3_small",
    )
    with pytest.raises(ValueError, match="missing from explicit label_map"):
        bad_adapter.validate_dataset()
