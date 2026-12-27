"""Compact CPU-friendly PyTorch Transformer adapter with semantic grouping (WP-12.5).

Uses deterministic synthetic `nn.TransformerEncoder` models (<50K parameters by default,
zero external downloads) so attention, QKV, output projection, FFN, embedding, norm,
and classification-head fault sensitivity can be evaluated cleanly on CPU-only hosts.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Literal, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from bitvigil.adapters.base import ModelAdapter
from bitvigil.metrics import BaselineMetrics, evaluate_classification_model
from bitvigil.models import (
    ModelManifest,
    build_model_manifest,
    verify_model_unchanged,
)

TransformerComponentGroup = Literal[
    "embedding",
    "attention_qkv",
    "attention_out",
    "ffn",
    "norm",
    "head",
    "other",
]

TRANSFORMER_GROUP_ORDER: tuple[TransformerComponentGroup, ...] = (
    "embedding",
    "attention_qkv",
    "attention_out",
    "ffn",
    "norm",
    "head",
    "other",
)


def classify_transformer_parameter(tensor_name: str) -> TransformerComponentGroup:
    """Deterministically assign a Transformer parameter/buffer name to a semantic group."""
    lower = tensor_name.lower()
    if any(tok in lower for tok in ("embed", "pos_embed", "token_embed", "position_embedding")):
        return "embedding"
    if any(tok in lower for tok in ("in_proj", "q_proj", "k_proj", "v_proj", "qkv")):
        return "attention_qkv"
    if any(tok in lower for tok in ("out_proj", "attn_out")):
        return "attention_out"
    if any(tok in lower for tok in ("linear1", "linear2", "ffn", "mlp")):
        return "ffn"
    if any(tok in lower for tok in ("norm", "layernorm", "rmsnorm")) or ".ln" in lower:
        return "norm"
    if any(tok in lower for tok in ("head", "classifier", "lm_head")) or lower.startswith("fc"):
        return "head"
    return "other"


class ComponentGroupSummary(BaseModel):
    """Parameter and byte counts aggregated per semantic Transformer component group."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: TransformerComponentGroup
    tensor_names: list[str] = Field(default_factory=list)
    tensor_count: int
    parameter_count: int
    byte_count: int


class CompactTransformerConfig(BaseModel):
    """Configuration for a deterministic synthetic `nn.TransformerEncoder` classifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocab_size: int = Field(default=32, ge=4, le=1024)
    seq_len: int = Field(default=8, ge=2, le=128)
    d_model: int = Field(default=32, ge=8, le=256)
    nhead: int = Field(default=4, ge=1, le=16)
    num_layers: int = Field(default=2, ge=1, le=6)
    dim_feedforward: int = Field(default=64, ge=8, le=512)
    num_classes: int = Field(default=4, ge=2, le=64)
    seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _check_divisible(self) -> CompactTransformerConfig:
        if self.d_model % self.nhead != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead}).")
        return self


class CompactTransformerClassifier(nn.Module):
    """Small, deterministic FP32 `nn.TransformerEncoder` sequence classifier.

    Inputs may be 2D integer token IDs `(batch, seq_len)` or float-encoded integer IDs
    (exact in IEEE 754 FP32 up to 2^24) so the model integrates directly with
    `evaluate_classification_model` without modifying CNN evaluation code.
    """

    def __init__(self, config: CompactTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.seq_len = config.seq_len

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, config.seq_len, config.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.num_classes)

        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"Expected 2D token input (batch, seq_len), got shape {tuple(x.shape)}."
            )
        if x.shape[1] > self.seq_len:
            raise ValueError(
                f"Input sequence length {x.shape[1]} exceeds configured seq_len {self.seq_len}."
            )
        if x.is_floating_point():
            if not bool(torch.isfinite(x).all().item()):
                raise ValueError("Non-finite values found in float-encoded token ID input.")
            token_ids = x.round().to(dtype=torch.long).clamp(0, self.vocab_size - 1)
        else:
            token_ids = x.to(dtype=torch.long).clamp(0, self.vocab_size - 1)

        seq = token_ids.shape[1]
        h = self.token_embedding(token_ids) + self.pos_embedding[:, :seq, :]
        h = self.encoder(h)
        h = self.final_norm(h)
        pooled = h.mean(dim=1)
        logits: torch.Tensor = self.head(pooled)
        return logits


def build_compact_transformer(config: CompactTransformerConfig) -> CompactTransformerClassifier:
    """Build a deterministically seeded FP32 `CompactTransformerClassifier` on CPU."""
    torch.manual_seed(config.seed)
    model = CompactTransformerClassifier(config)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def make_synthetic_token_dataloader(
    *,
    num_samples: int = 64,
    seq_len: int = 8,
    vocab_size: int = 32,
    num_classes: int = 4,
    batch_size: int = 16,
    seed: int = 42,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a deterministic synthetic token-classification DataLoader (offline)."""
    if num_samples <= 0 or seq_len <= 0 or vocab_size <= 1 or num_classes <= 1:
        raise ValueError(
            "Synthetic token dataset parameters must be positive (vocab/classes >= 2)."
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (num_samples, seq_len), generator=gen, dtype=torch.long)
    # Deterministic class label correlated with token sum so classes are balanced & reproducible.
    targets = (tokens.sum(dim=1) % num_classes).to(dtype=torch.long)
    dataset = cast(Dataset[tuple[torch.Tensor, torch.Tensor]], TensorDataset(tokens, targets))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


class PyTorchTransformerAdapter(ModelAdapter):
    """Modular CPU-only Transformer adapter implementing BitVigil's `ModelAdapter` contract."""

    def __init__(
        self,
        config: CompactTransformerConfig | None = None,
        *,
        model_id: str = "compact_transformer_encoder",
        device: str = "cpu",
        custom_model: torch.nn.Module | None = None,
        num_classes: int | None = None,
    ) -> None:
        if device != "cpu" and not torch.cuda.is_available():
            raise ValueError(f"Requested device '{device}' is unavailable on this host; use 'cpu'.")
        self.config = config or CompactTransformerConfig()
        self.model_id = model_id
        self.device = device
        self._custom_model = custom_model
        self._num_classes_override = num_classes

        self._model: torch.nn.Module | None = None
        self._baseline_state: dict[str, torch.Tensor] | None = None
        self._manifest: ModelManifest | None = None

    def load_model(self) -> torch.nn.Module:
        """Build or clone the Transformer once, freeze in eval mode, and record SHA-256."""
        if self._model is not None:
            return self._model

        if self._custom_model is not None:
            model = copy.deepcopy(self._custom_model)
            weights_source: Literal["none", "local", "torchvision"] = "none"
            weights_id = "custom_transformer_module"
            num_classes = self._num_classes_override
        else:
            model = build_compact_transformer(self.config)
            weights_source = "none"
            weights_id = f"synthetic_seed_{self.config.seed}"
            num_classes = self._num_classes_override or self.config.num_classes

        model = model.to(device=self.device, dtype=torch.float32)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self._model = model
        self._baseline_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self._manifest = build_model_manifest(
            model,
            model_id=self.model_id,
            architecture=model.__class__.__name__,
            weights_source=weights_source,
            weights_id=weights_id,
            device=self.device,
            num_classes=num_classes,
        )
        return self._model

    def inspect_model(self) -> ModelManifest:
        """Load if needed and return the canonical ModelManifest."""
        if self._manifest is None:
            self.load_model()
        assert self._manifest is not None
        return self._manifest

    def get_parameter_manifest(self) -> ModelManifest:
        """Alias returning the complete tensor manifest."""
        return self.inspect_model()

    def get_model_identity(self) -> dict[str, Any]:
        """Return compact identity metadata including semantic component counts."""
        manifest = self.inspect_model()
        groups = self.group_parameters()
        return {
            "model_id": manifest.model_id,
            "architecture": manifest.architecture,
            "framework": manifest.framework,
            "weights_source": manifest.weights_source,
            "weights_id": manifest.weights_id,
            "num_classes": manifest.num_classes,
            "total_parameters": manifest.total_parameters,
            "model_sha256": manifest.model_sha256,
            "component_groups": {g: len(names) for g, names in groups.items()},
        }

    def group_parameters(self) -> dict[TransformerComponentGroup, list[str]]:
        """Map each semantic Transformer group to its matching parameter tensor names."""
        model = self.load_model()
        grouped: dict[TransformerComponentGroup, list[str]] = defaultdict(list)
        for name, _ in model.named_parameters():
            grouped[classify_transformer_parameter(name)].append(name)
        return {g: sorted(grouped[g]) for g in TRANSFORMER_GROUP_ORDER if grouped[g]}

    def summarize_component_groups(self) -> list[ComponentGroupSummary]:
        """Aggregate tensor counts, parameter counts, and byte sizes per semantic group."""
        model = self.load_model()
        params = dict(model.named_parameters())
        grouped = self.group_parameters()
        summaries: list[ComponentGroupSummary] = []
        for group in TRANSFORMER_GROUP_ORDER:
            names = grouped.get(group, [])
            if not names:
                continue
            param_count = sum(int(params[n].numel()) for n in names)
            byte_count = sum(int(params[n].numel() * params[n].element_size()) for n in names)
            summaries.append(
                ComponentGroupSummary(
                    group=group,
                    tensor_names=names,
                    tensor_count=len(names),
                    parameter_count=param_count,
                    byte_count=byte_count,
                )
            )
        return summaries

    def clone_model(self) -> torch.nn.Module:
        """Return an isolated FP32 deep copy on the target device."""
        model = self.load_model()
        cloned = copy.deepcopy(model)
        cloned.eval()
        for param in cloned.parameters():
            param.requires_grad_(False)
        return cloned

    def restore_original_state(self) -> None:
        """Restore the internal baseline model from its verified CPU snapshot."""
        if self._model is None or self._baseline_state is None or self._manifest is None:
            raise RuntimeError("Model has not been loaded yet; nothing to restore.")
        self._model.load_state_dict(
            {k: v.to(device=self.device) for k, v in self._baseline_state.items()},
            strict=True,
        )
        verify_model_unchanged(self._model, self._manifest.model_sha256)

    def verify_unchanged(self) -> str:
        """Verify the internal baseline model still matches its initial SHA-256."""
        model = self.load_model()
        manifest = self.inspect_model()
        return verify_model_unchanged(model, manifest.model_sha256)

    def evaluate(
        self,
        dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        *,
        batch_size: int = 16,
    ) -> BaselineMetrics:
        """Evaluate cleanly and verify original model weights remained unchanged."""
        model = self.load_model()
        manifest = self.inspect_model()
        verify_model_unchanged(model, manifest.model_sha256)
        metrics = evaluate_classification_model(
            model,
            dataloader,
            device=self.device,
            batch_size=batch_size,
        )
        verify_model_unchanged(model, manifest.model_sha256)
        return metrics
