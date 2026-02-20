"""Evaluation metrics for SafeSpeech."""

import os

import numpy as np
from bert_score import score as bert_score_func
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from safespeech.utils import get_logger

logger = get_logger("training.metrics")


def compute_classification_metrics(
    predictions: list[int] | np.ndarray,
    labels: list[int] | np.ndarray,
    average: str = "macro",
) -> dict[str, float]:
    """
    Compute classification metrics.

    Args:
        predictions: Predicted labels
        labels: Ground truth labels
        average: Averaging method for multi-class ('macro', 'micro', 'weighted')

    Returns:
        Dictionary with accuracy, precision, recall, f1
    """
    predictions = np.array(predictions)
    labels = np.array(labels)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average=average, zero_division=0)
    recall = recall_score(labels, predictions, average=average, zero_division=0)
    f1 = f1_score(labels, predictions, average=average, zero_division=0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_bertscore(
    candidates: list[str],
    references: list[str],
    lang: str = "other",
    rescale: bool = False,
) -> dict[str, float]:
    """
    Compute BERTScore between candidate and reference texts.

    Args:
        candidates: Generated/mitigated texts
        references: Original texts
        lang: Language code
        rescale: Whether to rescale with baseline

    Returns:
        Dictionary with precision, recall, f1 (averaged)
    """
    if os.getenv("SAFESPEECH_SKIP_BERTSCORE", "").strip() in {"1", "true", "TRUE"}:
        return {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
        }

    precision_scores, recall_scores, f1_scores = bert_score_func(
        candidates,
        references,
        lang=lang,
        rescale_with_baseline=rescale,
        verbose=False,
    )

    return {
        "bertscore_precision": precision_scores.mean().item(),
        "bertscore_recall": recall_scores.mean().item(),
        "bertscore_f1": f1_scores.mean().item(),
    }


def compute_mitigation_metrics(
    original_labels: list[int],
    mitigated_labels: list[int],
    original_texts: list[str],
    mitigated_texts: list[str],
    include_bertscore: bool = True,
) -> dict[str, float]:
    """
    Compute metrics for hate mitigation evaluation.

    Args:
        original_labels: Original classification labels
        mitigated_labels: Labels after mitigation
        original_texts: Original texts
        mitigated_texts: Mitigated texts

    Returns:
        Dictionary with mitigation success rate and BERTScore
    """
    total_hate = sum(1 for label in original_labels if label == 1)
    successfully_mitigated = sum(
        1 for orig, mit in zip(original_labels, mitigated_labels) if orig == 1 and mit == 0
    )

    mitigation_success_rate = successfully_mitigated / total_hate if total_hate > 0 else 0.0

    bert_scores = (
        compute_bertscore(mitigated_texts, original_texts)
        if include_bertscore
        else {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
        }
    )

    return {
        "mitigation_success_rate": mitigation_success_rate,
        "total_hate_texts": total_hate,
        "successfully_mitigated": successfully_mitigated,
        **bert_scores,
    }


class MetricTracker:
    """Track metrics across training epochs."""

    def __init__(self):
        self.history: dict[str, list[float]] = {}

    def update(self, metrics: dict[str, float]) -> None:
        """Add metrics for current epoch."""
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)

    def get_best(self, metric: str, mode: str = "max") -> tuple[int, float]:
        """
        Get best epoch and value for a metric.

        Args:
            metric: Metric name
            mode: 'max' or 'min'

        Returns:
            Tuple of (best_epoch, best_value)
        """
        values = self.history.get(metric, [])
        if not values:
            return -1, 0.0

        if mode == "max":
            best_idx = np.argmax(values)
        else:
            best_idx = np.argmin(values)

        return int(best_idx), values[best_idx]

    def get_latest(self, metric: str) -> float:
        """Get latest value for a metric."""
        values = self.history.get(metric, [])
        return values[-1] if values else 0.0

    def summary(self) -> dict[str, dict[str, float]]:
        """Get summary statistics for all metrics."""
        summary = {}
        for key, values in self.history.items():
            if values:
                summary[key] = {
                    "min": min(values),
                    "max": max(values),
                    "mean": np.mean(values),
                    "last": values[-1],
                }
        return summary


def compute_metrics_for_trainer(eval_pred) -> dict[str, float]:
    """
    Compute metrics compatible with HuggingFace Trainer.

    Args:
        eval_pred: EvalPrediction namedtuple with predictions and label_ids

    Returns:
        Dictionary of metrics
    """
    predictions = np.argmax(eval_pred.predictions, axis=-1)
    labels = eval_pred.label_ids

    return compute_classification_metrics(predictions, labels)
