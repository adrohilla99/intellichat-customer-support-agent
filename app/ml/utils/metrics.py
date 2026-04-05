"""Evaluation metric helpers for the intent classifier."""

import numpy as np


def class_accuracy(
    y_true: list[int], y_pred: list[int], label_map: dict[str, int]
) -> dict[str, float]:
    """Compute per-class accuracy given ground truth and predicted labels.

    Args:
        y_true: Ground truth label indices.
        y_pred: Predicted label indices.
        label_map: Mapping of intent tag -> index.

    Returns:
        Dict of intent_tag -> accuracy (0.0-1.0).
    """
    index_to_tag = {v: k for k, v in label_map.items()}
    correct: dict[int, int] = {}
    total: dict[int, int] = {}

    for true, pred in zip(y_true, y_pred):
        total[true] = total.get(true, 0) + 1
        if true == pred:
            correct[true] = correct.get(true, 0) + 1

    return {
        index_to_tag[idx]: correct.get(idx, 0) / count
        for idx, count in total.items()
        if idx in index_to_tag
    }
