"""Evaluation metrics with explicit, hand-checkable definitions."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


def _check_pairs(y_true: Sequence[float], y_pred: Sequence[float]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("metrics require at least one example")


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root mean squared error: sqrt(mean((y_true - y_pred)^2))."""
    _check_pairs(y_true, y_pred)
    return math.sqrt(
        sum((true - predicted) ** 2 for true, predicted in zip(y_true, y_pred))
        / len(y_true)
    )


def accuracy(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Fraction of exactly matching labels."""
    _check_pairs(y_true, y_pred)
    correct = sum(1 for true, predicted in zip(y_true, y_pred) if true == predicted)
    return correct / len(y_true)


def confusion_matrix(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> list[list[int]]:
    """Binary 2x2 matrix: ``[[TN, FP], [FN, TP]]`` for labels 0 and 1."""
    _check_pairs(y_true, y_pred)
    matrix = [[0, 0], [0, 0]]
    for true, predicted in zip(y_true, y_pred):
        if true not in (0, 1) or predicted not in (0, 1):
            raise ValueError("confusion_matrix supports binary labels 0 and 1 only")
        matrix[int(true)][int(predicted)] += 1
    return matrix


def cluster_accuracy(
    y_true: Sequence[float], cluster_labels: Sequence[int]
) -> float:
    """Accuracy after mapping each cluster to its majority true label.

    Cluster ids are arbitrary, so this is the standard permutation-free sanity
    check used for demos. It is not an optimal assignment (no Hungarian match).
    """
    _check_pairs(y_true, cluster_labels)
    mapping: dict[int, float] = {}
    for cluster in sorted(set(cluster_labels)):
        members = [label for label, assigned in zip(y_true, cluster_labels) if assigned == cluster]
        counts = Counter(members)
        mapping[cluster] = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    predicted = [mapping[cluster] for cluster in cluster_labels]
    return sum(1 for true, mapped in zip(y_true, predicted) if true == mapped) / len(y_true)
