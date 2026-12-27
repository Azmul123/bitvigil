"""Dataset adapters: deterministic synthetic fixtures and synset-mapped ImageFolder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

from bitvigil.adapters.base import DatasetAdapter, DatasetManifest
from bitvigil.models import get_pretrained_model_spec


def imagenet_eval_transform(
    model_name: str = "mobilenet_v3_small",
) -> tuple[transforms.Compose, dict[str, Any]]:
    """Build standard reproducible ImageNet evaluation preprocessing for a model spec."""
    spec = get_pretrained_model_spec(model_name)
    transform = transforms.Compose(
        [
            transforms.Resize(spec.resize_size),
            transforms.CenterCrop(spec.crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(spec.normalize_mean), std=list(spec.normalize_std)),
        ]
    )
    manifest = {
        "resize_size": spec.resize_size,
        "crop_size": spec.crop_size,
        "normalize_mean": list(spec.normalize_mean),
        "normalize_std": list(spec.normalize_std),
        "dtype": "float32",
        "layout": "NCHW",
    }
    return transform, manifest


class SyntheticClassificationDatasetAdapter(DatasetAdapter):
    """Deterministic in-memory synthetic dataset for fast offline unit & integration tests."""

    def __init__(
        self,
        *,
        num_samples: int = 16,
        input_shape: tuple[int, int, int] = (3, 224, 224),
        num_classes: int = 1000,
        batch_size: int = 8,
        seed: int = 42,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        self.num_samples = num_samples
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.seed = seed
        self._dataset: TensorDataset | None = None
        self._sha256: str | None = None

    def _build(self) -> tuple[TensorDataset, str]:
        if self._dataset is not None and self._sha256 is not None:
            return self._dataset, self._sha256

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        images = torch.randn((self.num_samples, *self.input_shape), generator=gen)
        labels = torch.randint(0, self.num_classes, (self.num_samples,), generator=gen)

        hasher = hashlib.sha256()
        hasher.update(f"synthetic|{self.seed}|{self.input_shape}|{self.num_classes}|".encode())
        hasher.update(images.numpy().tobytes())
        hasher.update(labels.numpy().tobytes())

        self._dataset = TensorDataset(images, labels)
        self._sha256 = hasher.hexdigest()
        return self._dataset, self._sha256

    def validate_dataset(self) -> None:
        self._build()

    def load_dataset(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        dataset, _ = self._build()
        typed_ds = cast(Dataset[tuple[torch.Tensor, torch.Tensor]], dataset)
        return DataLoader(typed_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)

    def get_preprocessing_manifest(self) -> dict[str, Any]:
        return {
            "kind": "synthetic_standard_normal",
            "input_shape": list(self.input_shape),
            "dtype": "float32",
            "layout": "NCHW",
        }

    def get_dataset_identity(self) -> DatasetManifest:
        dataset, digest = self._build()
        unique_labels = sorted({int(dataset[i][1].item()) for i in range(len(dataset))})
        return DatasetManifest(
            dataset_id=f"synthetic-{self.seed}",
            name="synthetic-classification-fixture",
            source="in-memory deterministic generator (for testing only)",
            split="synthetic",
            sample_count=len(dataset),
            num_classes_in_subset=len(unique_labels),
            class_mapping={},
            preprocessing=self.get_preprocessing_manifest(),
            dataset_sha256=digest,
            seed=self.seed,
            license_notes="Generated deterministically in memory; no external data.",
        )


class ImageFolderSynsetDatasetAdapter(DatasetAdapter):
    """Local ImageFolder adapter with explicit folder-to-model-class-index mapping.

    Requires an explicit `label_map` (e.g. WordNet synset ID -> ImageNet-1k class index)
    so incompatible datasets (such as CIFAR-10) can never be silently evaluated against
    an unmodified 1,000-class ImageNet model.
    """

    def __init__(
        self,
        root: Path,
        label_map: dict[str, int],
        *,
        model_name: str = "mobilenet_v3_small",
        dataset_name: str = "local-imagefolder-synset",
        split: str = "val",
        batch_size: int = 16,
        max_samples: int | None = None,
        seed: int = 42,
        license_notes: str = "Verify underlying dataset license and terms before redistribution.",
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive when provided.")
        if not label_map:
            raise ValueError("label_map must explicitly map folder names to model class indices.")

        self.root = root
        self.label_map = dict(label_map)
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.split = split
        self.batch_size = batch_size
        self.max_samples = max_samples
        self.seed = seed
        self.license_notes = license_notes

        self._transform, self._preproc_manifest = imagenet_eval_transform(model_name)
        self._base_dataset: datasets.ImageFolder | None = None
        self._selected_indices: list[int] | None = None
        self._sha256: str | None = None

    @classmethod
    def from_label_map_file(
        cls,
        root: Path,
        label_map_path: Path,
        **kwargs: Any,
    ) -> ImageFolderSynsetDatasetAdapter:
        """Construct an adapter loading `label_map` from a JSON mapping file."""
        if not label_map_path.is_file():
            raise FileNotFoundError(f"Label map file not found: {label_map_path}")
        raw = json.loads(label_map_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in raw.items()
        ):
            raise ValueError(
                f"Expected JSON object mapping folder names (str) to class indices (int) "
                f"in '{label_map_path}'."
            )
        return cls(root=root, label_map=raw, **kwargs)

    def _prepare(self) -> tuple[datasets.ImageFolder, list[int], str]:
        if (
            self._base_dataset is not None
            and self._selected_indices is not None
            and self._sha256 is not None
        ):
            return self._base_dataset, self._selected_indices, self._sha256

        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")

        base = datasets.ImageFolder(root=str(self.root), transform=self._transform)
        if len(base) == 0:
            raise ValueError(f"No images found under dataset directory: {self.root}")

        unmapped = [cls_name for cls_name in base.classes if cls_name not in self.label_map]
        if unmapped:
            raise ValueError(
                f"Dataset folders missing from explicit label_map: {unmapped}. "
                "Refusing to evaluate unmapped classes against the target model."
            )

        spec = get_pretrained_model_spec(self.model_name)
        invalid_indices = {
            k: v for k, v in self.label_map.items() if not (0 <= v < spec.num_classes)
        }
        if invalid_indices:
            raise ValueError(
                f"label_map indices out of range [0, {spec.num_classes}): {invalid_indices}"
            )

        folder_idx_to_model_idx = {
            idx: self.label_map[cls_name] for idx, cls_name in enumerate(base.classes)
        }
        base.target_transform = lambda y: folder_idx_to_model_idx[int(y)]

        all_indices = list(range(len(base)))
        if self.max_samples is not None and self.max_samples < len(all_indices):
            rng = np.random.default_rng(self.seed)
            chosen = rng.choice(all_indices, size=self.max_samples, replace=False)
            selected = sorted(int(i) for i in chosen.tolist())
        else:
            selected = all_indices

        hasher = hashlib.sha256()
        hasher.update(f"{self.dataset_name}|{self.split}|{self.seed}|".encode())
        for idx in selected:
            file_path, folder_label = base.samples[idx]
            path_obj = Path(file_path)
            rel_path = path_obj.relative_to(self.root).as_posix()
            mapped_label = folder_idx_to_model_idx[folder_label]
            file_hasher = hashlib.sha256()
            with path_obj.open("rb") as img_file:
                for chunk in iter(lambda: img_file.read(65536), b""):
                    file_hasher.update(chunk)
            hasher.update(f"{rel_path}|{mapped_label}|{file_hasher.hexdigest()}\n".encode())

        self._base_dataset = base
        self._selected_indices = selected
        self._sha256 = hasher.hexdigest()
        return base, selected, self._sha256

    def validate_dataset(self) -> None:
        self._prepare()

    def load_dataset(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        base, selected, _ = self._prepare()
        subset: Subset[Any] = Subset(base, selected)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=False, num_workers=0)

    def get_preprocessing_manifest(self) -> dict[str, Any]:
        return dict(self._preproc_manifest)

    def get_dataset_identity(self) -> DatasetManifest:
        base, selected, digest = self._prepare()
        observed_folders = sorted({base.classes[base.samples[i][1]] for i in selected})
        used_mapping = {folder: self.label_map[folder] for folder in observed_folders}
        return DatasetManifest(
            dataset_id=f"{self.dataset_name}-{self.split}",
            name=self.dataset_name,
            source=str(self.root),
            split=self.split,
            sample_count=len(selected),
            num_classes_in_subset=len(observed_folders),
            class_mapping=used_mapping,
            preprocessing=self.get_preprocessing_manifest(),
            dataset_sha256=digest,
            seed=self.seed,
            license_notes=self.license_notes,
        )
