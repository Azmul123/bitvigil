"""Model metadata, manifests, checksums, and safe weight loading."""

from bitvigil.models.loading import (
    SUPPORTED_PRETRAINED_MODELS,
    PretrainedModelSpec,
    UnsupportedModelFormatError,
    get_pretrained_model_spec,
    safe_load_state_dict,
    safe_save_state_dict_safetensors,
)
from bitvigil.models.manifest import (
    ModelIntegrityError,
    ModelManifest,
    TensorInfo,
    build_model_manifest,
    compute_state_dict_sha256,
    compute_tensor_sha256,
    verify_model_unchanged,
)

__all__ = [
    "SUPPORTED_PRETRAINED_MODELS",
    "ModelIntegrityError",
    "ModelManifest",
    "PretrainedModelSpec",
    "TensorInfo",
    "UnsupportedModelFormatError",
    "build_model_manifest",
    "compute_state_dict_sha256",
    "compute_tensor_sha256",
    "get_pretrained_model_spec",
    "safe_load_state_dict",
    "safe_save_state_dict_safetensors",
    "verify_model_unchanged",
]
