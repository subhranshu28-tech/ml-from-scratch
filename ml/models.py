"""Batch gradient descent models and Lloyd's k-means, pure Python."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence


def _validate_xy(X: Sequence[Sequence[float]], y: Sequence[float] | None = None) -> int:
    if not X:
        raise ValueError("X must contain at least one row")
    width = len(X[0])
    if width == 0:
        raise ValueError("X rows must contain at least one feature")
    if any(len(row) != width for row in X):
        raise ValueError("all X rows must have the same number of features")
    if y is not None:
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of rows")
        if not y:
            raise ValueError("y must contain at least one value")
    return width


def _dot(weights: Sequence[float], row: Sequence[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, row))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class LinearRegression:
    """Ordinary least squares fit with full-batch gradient descent."""

    def __init__(self, learning_rate: float = 0.05, epochs: int = 1000) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: list[float] = []
        self.bias = 0.0
        self.loss_history: list[float] = []
        self.n_features = 0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "LinearRegression":
        n_features = _validate_xy(X, y)
        n = len(X)
        self.n_features = n_features
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            errors = [
                _dot(self.weights, row) + self.bias - target
                for row, target in zip(X, y)
            ]
            gradient_w = [
                (2.0 / n) * sum(error * row[j] for error, row in zip(errors, X))
                for j in range(n_features)
            ]
            gradient_b = (2.0 / n) * sum(errors)
            self.weights = [
                weight - self.learning_rate * gradient
                for weight, gradient in zip(self.weights, gradient_w)
            ]
            self.bias -= self.learning_rate * gradient_b
            self.loss_history.append(sum(error * error for error in errors) / n)
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[float]:
        if not self.weights:
            raise RuntimeError("model is not fitted")
        for row in X:
            if len(row) != self.n_features:
                raise ValueError(f"expected {self.n_features} features per row")
        return [_dot(self.weights, row) + self.bias for row in X]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "linear",
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "n_features": self.n_features,
            "weights": self.weights,
            "bias": self.bias,
            "loss_history": self.loss_history,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LinearRegression":
        model = cls(
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
        )
        model.n_features = int(payload["n_features"])
        model.weights = [float(value) for value in payload["weights"]]
        model.bias = float(payload["bias"])
        model.loss_history = [float(value) for value in payload.get("loss_history", [])]
        return model


class LogisticRegression:
    """Binary logistic regression trained by minimizing log loss."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 800) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: list[float] = []
        self.bias = 0.0
        self.loss_history: list[float] = []
        self.n_features = 0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "LogisticRegression":
        n_features = _validate_xy(X, y)
        if any(value not in (0, 1) for value in y):
            raise ValueError("logistic regression requires binary labels 0 and 1")
        n = len(X)
        self.n_features = n_features
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            probabilities = [self._probability(row) for row in X]
            errors = [probability - target for probability, target in zip(probabilities, y)]
            gradient_w = [
                (1.0 / n) * sum(error * row[j] for error, row in zip(errors, X))
                for j in range(n_features)
            ]
            gradient_b = (1.0 / n) * sum(errors)
            self.weights = [
                weight - self.learning_rate * gradient
                for weight, gradient in zip(self.weights, gradient_w)
            ]
            self.bias -= self.learning_rate * gradient_b
            loss = -sum(
                target * math.log(max(probability, 1e-12))
                + (1 - target) * math.log(max(1 - probability, 1e-12))
                for probability, target in zip(probabilities, y)
            ) / n
            self.loss_history.append(loss)
        return self

    def _probability(self, row: Sequence[float]) -> float:
        return _sigmoid(_dot(self.weights, row) + self.bias)

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        if not self.weights:
            raise RuntimeError("model is not fitted")
        for row in X:
            if len(row) != self.n_features:
                raise ValueError(f"expected {self.n_features} features per row")
        return [self._probability(row) for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if probability >= 0.5 else 0 for probability in self.predict_proba(X)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "logistic",
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "n_features": self.n_features,
            "weights": self.weights,
            "bias": self.bias,
            "loss_history": self.loss_history,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LogisticRegression":
        model = cls(
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
        )
        model.n_features = int(payload["n_features"])
        model.weights = [float(value) for value in payload["weights"]]
        model.bias = float(payload["bias"])
        model.loss_history = [float(value) for value in payload.get("loss_history", [])]
        return model


def _squared_distance(left: Sequence[float], right: Sequence[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right))


class KMeans:
    """Lloyd's algorithm with seeded k-means++ initialization."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, seed: int = 7) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be positive")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed
        self.centers: list[list[float]] = []
        self.labels_: list[int] = []
        self.inertia = 0.0
        self.n_features = 0

    def fit(self, X: Sequence[Sequence[float]]) -> "KMeans":
        n_features = _validate_xy(X)
        if self.n_clusters > len(X):
            raise ValueError("n_clusters cannot exceed the number of rows")
        self.n_features = n_features
        rng = random.Random(self.seed)
        self.centers = self._init_centers(X, rng)
        labels, inertia = self._assign(X)

        for _ in range(self.max_iter):
            self.centers = self._recompute_centers(X, labels)
            new_labels, new_inertia = self._assign(X)
            if new_labels == labels:
                labels, inertia = new_labels, new_inertia
                break
            labels, inertia = new_labels, new_inertia

        self.labels_ = labels
        self.inertia = inertia
        return self

    def _init_centers(
        self, X: Sequence[Sequence[float]], rng: random.Random
    ) -> list[list[float]]:
        centers = [list(X[rng.randrange(len(X))])]
        while len(centers) < self.n_clusters:
            distances = [
                min(_squared_distance(point, center) for center in centers)
                for point in X
            ]
            total = sum(distances)
            if total <= 0:
                unused = next(
                    (list(point) for point in X if list(point) not in centers),
                    list(X[len(centers) % len(X)]),
                )
                centers.append(unused)
                continue
            threshold = rng.random() * total
            running = 0.0
            chosen = X[-1]
            for point, distance in zip(X, distances):
                running += distance
                if running >= threshold:
                    chosen = point
                    break
            centers.append(list(chosen))
        return centers

    def _assign(
        self, X: Sequence[Sequence[float]]
    ) -> tuple[list[int], float]:
        labels: list[int] = []
        inertia = 0.0
        for point in X:
            distances = [
                _squared_distance(point, center) for center in self.centers
            ]
            best = min(range(len(distances)), key=lambda index: (distances[index], index))
            labels.append(best)
            inertia += distances[best]
        return labels, inertia

    def _recompute_centers(
        self, X: Sequence[Sequence[float]], labels: Sequence[int]
    ) -> list[list[float]]:
        sums = [[0.0] * self.n_features for _ in range(self.n_clusters)]
        counts = [0] * self.n_clusters
        for point, label in zip(X, labels):
            counts[label] += 1
            for index, value in enumerate(point):
                sums[label][index] += value

        centers: list[list[float]] = []
        for cluster in range(self.n_clusters):
            if counts[cluster] == 0:
                # Re-seed an empty cluster with the point farthest from its center.
                farthest_index = max(
                    range(len(X)),
                    key=lambda index: (
                        _squared_distance(X[index], self.centers[labels[index]]),
                        -index,
                    ),
                )
                centers.append(list(X[farthest_index]))
            else:
                centers.append(
                    [total / counts[cluster] for total in sums[cluster]]
                )
        return centers

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        if not self.centers:
            raise RuntimeError("model is not fitted")
        for row in X:
            if len(row) != self.n_features:
                raise ValueError(f"expected {self.n_features} features per row")
        labels, _ = self._assign(X)
        return labels

    def inertia_on(self, X: Sequence[Sequence[float]]) -> float:
        """Sum of squared distances from rows to their nearest centers."""
        self.predict(X)  # validates shape and fitted state
        _, inertia = self._assign(X)
        return inertia

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "kmeans",
            "n_clusters": self.n_clusters,
            "max_iter": self.max_iter,
            "seed": self.seed,
            "n_features": self.n_features,
            "centers": self.centers,
            "labels": self.labels_,
            "inertia": self.inertia,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KMeans":
        model = cls(
            n_clusters=int(payload["n_clusters"]),
            max_iter=int(payload["max_iter"]),
            seed=int(payload["seed"]),
        )
        model.n_features = int(payload["n_features"])
        model.centers = [[float(value) for value in center] for center in payload["centers"]]
        model.labels_ = [int(value) for value in payload.get("labels", [])]
        model.inertia = float(payload.get("inertia", 0.0))
        return model
