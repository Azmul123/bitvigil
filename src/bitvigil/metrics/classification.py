"""Classification and baseline evaluation metrics for BitVigil."""

from __future__ import annotations

import math
import time
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader


class MetricDirection:
    """Standard metric optimization directions."""

    HIGHER_IS_BETTER: Literal["higher_is_better"] = "higher_is_better"
    LOWER_IS_BETTER: Literal["lower_is_better"] = "lower_is_better"


class BaselineMetrics(BaseModel):
    """Structured clean baseline evaluation metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_samples: int
    num_observed_classes: int
    accuracy: float
    top5_accuracy: float | None = None
    mean_cross_entropy_loss: float | None = None
    non_finite_loss_count: int = 0
    non_finite_prediction_count: int
    mean_latency_ms_per_sample: float
    throughput_samples_per_sec: float
    wall_time_sec: float
    batch_size: int
    device: str
    per_class_recall: dict[str, float] = Field(default_factory=dict)
    top_confusions: list[dict[str, int]] = Field(default_factory=list)


def evaluate_classification_model(
    model: torch.nn.Module,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: str = "cpu",
    batch_size: int = 16,
    max_top_confusions: int = 20,
) -> BaselineMetrics:
    """Evaluate a classification model in inference mode without mutating weights.

    Tracks non-finite logits explicitly so NaN/Inf predictions never disappear silently.
    """
    was_training = model.training
    model.eval()

    total_samples = 0
    correct_top1 = 0
    correct_top5 = 0
    has_top5 = False
    non_finite_count = 0
    finite_loss_sum = 0.0
    finite_loss_count = 0
    non_finite_loss_count = 0

    class_totals: dict[int, int] = {}
    class_correct: dict[int, int] = {}
    confusion_counts: dict[tuple[int, int], int] = {}

    start = time.perf_counter()
    try:
        with torch.inference_mode():
            for inputs, targets in dataloader:
                x = inputs.to(device=device, dtype=torch.float32)
                y = targets.to(device=device, dtype=torch.long)
                logits = model(x)
                if logits.ndim != 2:
                    raise ValueError(
                        "Expected 2D logits tensor (batch, classes), "
                        f"got shape {tuple(logits.shape)}."
                    )

                batch_n = int(y.shape[0])
                num_classes = int(logits.shape[1])
                total_samples += batch_n

                finite_mask = torch.isfinite(logits).all(dim=1)
                non_finite_count += int((~finite_mask).sum().item())

                per_sample_loss = torch.nn.functional.cross_entropy(logits, y, reduction="none")
                finite_loss_mask = torch.isfinite(per_sample_loss)
                non_finite_loss_count += int((~finite_loss_mask).sum().item())
                if bool(finite_loss_mask.any().item()):
                    finite_loss_sum += float(per_sample_loss[finite_loss_mask].sum().item())
                    finite_loss_count += int(finite_loss_mask.sum().item())

                preds_top1 = logits.argmax(dim=1)
                top1_matches = (preds_top1 == y) & finite_mask
                correct_top1 += int(top1_matches.sum().item())

                if num_classes >= 5:
                    has_top5 = True
                    top5_indices = logits.topk(k=5, dim=1).indices
                    top5_matches = (top5_indices == y.unsqueeze(1)).any(dim=1) & finite_mask
                    correct_top5 += int(top5_matches.sum().item())

                y_list = y.cpu().tolist()
                pred_list = preds_top1.cpu().tolist()
                fin_list = finite_mask.cpu().tolist()
                for true_cls, pred_cls, is_fin in zip(y_list, pred_list, fin_list, strict=True):
                    class_totals[true_cls] = class_totals.get(true_cls, 0) + 1
                    if is_fin and pred_cls == true_cls:
                        class_correct[true_cls] = class_correct.get(true_cls, 0) + 1
                    elif is_fin:
                        pair = (true_cls, pred_cls)
                        confusion_counts[pair] = confusion_counts.get(pair, 0) + 1
    finally:
        if was_training:
            model.train()

    wall_time = max(time.perf_counter() - start, 1e-9)
    if total_samples == 0:
        raise ValueError("Cannot compute baseline metrics on an empty dataset.")

    accuracy = correct_top1 / total_samples
    top5_accuracy = (correct_top5 / total_samples) if has_top5 else None
    mean_loss = (finite_loss_sum / finite_loss_count) if finite_loss_count > 0 else None
    mean_latency_ms = (wall_time / total_samples) * 1000.0
    throughput = total_samples / wall_time

    per_class_recall = {
        str(cls_id): round(class_correct.get(cls_id, 0) / count, 6)
        for cls_id, count in sorted(class_totals.items())
    }
    sorted_confusions = sorted(
        confusion_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
    )[:max_top_confusions]
    top_confusions = [
        {"true_class": t, "predicted_class": p, "count": c} for (t, p), c in sorted_confusions
    ]

    for val in (accuracy, mean_latency_ms, throughput, wall_time):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite summary metric computed: {val}")

    return BaselineMetrics(
        num_samples=total_samples,
        num_observed_classes=len(class_totals),
        accuracy=round(accuracy, 6),
        top5_accuracy=round(top5_accuracy, 6) if top5_accuracy is not None else None,
        mean_cross_entropy_loss=round(mean_loss, 6) if mean_loss is not None else None,
        non_finite_loss_count=non_finite_loss_count,
        non_finite_prediction_count=non_finite_count,
        mean_latency_ms_per_sample=round(mean_latency_ms, 4),
        throughput_samples_per_sec=round(throughput, 3),
        wall_time_sec=round(wall_time, 4),
        batch_size=batch_size,
        device=device,
        per_class_recall=per_class_recall,
        top_confusions=top_confusions,
    )
