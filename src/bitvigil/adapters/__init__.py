"""Model and dataset adapters for BitVigil."""

from bitvigil.adapters.base import DatasetAdapter, DatasetManifest, ModelAdapter
from bitvigil.adapters.datasets import (
    ImageFolderSynsetDatasetAdapter,
    SyntheticClassificationDatasetAdapter,
    imagenet_eval_transform,
)
from bitvigil.adapters.pytorch_cnn import MODEL_BUILDERS, PyTorchCNNAdapter
from bitvigil.adapters.transformer import (
    TRANSFORMER_GROUP_ORDER,
    CompactTransformerClassifier,
    CompactTransformerConfig,
    ComponentGroupSummary,
    PyTorchTransformerAdapter,
    TransformerComponentGroup,
    build_compact_transformer,
    classify_transformer_parameter,
    make_synthetic_token_dataloader,
)

__all__ = [
    "MODEL_BUILDERS",
    "TRANSFORMER_GROUP_ORDER",
    "CompactTransformerClassifier",
    "CompactTransformerConfig",
    "ComponentGroupSummary",
    "DatasetAdapter",
    "DatasetManifest",
    "ImageFolderSynsetDatasetAdapter",
    "ModelAdapter",
    "PyTorchCNNAdapter",
    "PyTorchTransformerAdapter",
    "SyntheticClassificationDatasetAdapter",
    "TransformerComponentGroup",
    "build_compact_transformer",
    "classify_transformer_parameter",
    "imagenet_eval_transform",
    "make_synthetic_token_dataloader",
]
