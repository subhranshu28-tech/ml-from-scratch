"""CSV loading and reproducible synthetic datasets."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Sequence


def load_csv(
    path: str | Path,
    target: str | None = None,
    features: Sequence[str] | None = None,
) -> tuple[list[list[float]], list[float] | None, list[str]]:
    """Load numeric features (and optional target) from a header CSV.

    ``features`` defaults to every numeric column except ``target``. Blank or
    non-numeric values raise ``ValueError`` with the physical line number.
    """
    source = Path(path)
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {source}")
        header = list(reader.fieldnames)

        if target is not None and target not in header:
            raise ValueError(f"target column {target!r} not found in {source}")

        selected = list(features) if features is not None else [
            column for column in header if column != target
        ]
        if not selected:
            raise ValueError("no feature columns selected")
        missing = [column for column in selected if column not in header]
        if missing:
            raise ValueError(f"feature column(s) not found: {', '.join(missing)}")
        if target is not None and target in selected:
            raise ValueError("target column cannot also be a feature")

        rows_x: list[list[float]] = []
        rows_y: list[float] = []
        for row in reader:
            line = reader.line_num
            values: list[float] = []
            for column in selected:
                raw = (row.get(column) or "").strip()
                if raw == "":
                    raise ValueError(f"{source}:{line}: missing value for {column!r}")
                try:
                    value = float(raw)
                except ValueError as exc:
                    raise ValueError(
                        f"{source}:{line}: non-numeric value for {column!r}: {raw!r}"
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(f"{source}:{line}: non-finite value for {column!r}")
                values.append(value)
            rows_x.append(values)

            if target is not None:
                raw_target = (row.get(target) or "").strip()
                if raw_target == "":
                    raise ValueError(f"{source}:{line}: missing target {target!r}")
                try:
                    rows_y.append(float(raw_target))
                except ValueError as exc:
                    raise ValueError(
                        f"{source}:{line}: non-numeric target {target!r}: {raw_target!r}"
                    ) from exc

    if not rows_x:
        raise ValueError(f"CSV has no data rows: {source}")
    return rows_x, (rows_y if target is not None else None), selected


def generate_linear(
    n: int = 100, seed: int = 7, noise: float = 0.5
) -> tuple[list[list[float]], list[float]]:
    """One-feature regression data from ``y = 2.5x - 1.2 + noise``."""
    if n <= 0:
        raise ValueError("n must be positive")
    if noise < 0:
        raise ValueError("noise must be non-negative")
    rng = random.Random(seed)
    xs: list[list[float]] = []
    ys: list[float] = []
    for _ in range(n):
        x = rng.uniform(-3.0, 3.0)
        xs.append([x])
        ys.append(2.5 * x - 1.2 + rng.gauss(0.0, noise))
    return xs, ys


def generate_logistic(
    n: int = 200, seed: int = 7
) -> tuple[list[list[float]], list[float]]:
    """Two well-separated Gaussian blobs with binary labels 0 and 1."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    xs: list[list[float]] = []
    ys: list[float] = []
    for index in range(n):
        label = index % 2
        center = (-1.5, -1.5) if label == 0 else (1.5, 1.5)
        xs.append([center[0] + rng.gauss(0.0, 0.7), center[1] + rng.gauss(0.0, 0.7)])
        ys.append(float(label))
    return xs, ys


def generate_clusters(
    n: int = 150, k: int = 3, seed: int = 7
) -> tuple[list[list[float]], list[float]]:
    """Gaussian clusters around fixed centers, labelled 0..k-1 for evaluation."""
    centers = [(0.0, 0.0), (6.0, 0.0), (3.0, 5.0), (9.0, 5.0), (0.0, 7.0)]
    if n <= 0:
        raise ValueError("n must be positive")
    if not 1 <= k <= len(centers):
        raise ValueError(f"k must be between 1 and {len(centers)}")
    rng = random.Random(seed)
    xs: list[list[float]] = []
    ys: list[float] = []
    for index in range(n):
        label = index % k
        cx, cy = centers[label]
        xs.append([cx + rng.gauss(0.0, 0.6), cy + rng.gauss(0.0, 0.6)])
        ys.append(float(label))
    return xs, ys
