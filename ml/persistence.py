"""JSON model persistence with explicit type dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import KMeans, LinearRegression, LogisticRegression

MODEL_TYPES = {
    "linear": LinearRegression,
    "logistic": LogisticRegression,
    "kmeans": KMeans,
}


def save_model(model: Any, path: str | Path) -> Path:
    """Serialize a fitted model to UTF-8 JSON, creating parent directories."""
    if not hasattr(model, "to_dict"):
        raise TypeError("model must provide to_dict()")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(model.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def load_model(path: str | Path) -> Any:
    """Load a model JSON file, rejecting unknown model types."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    model_type = payload.get("type")
    if model_type not in MODEL_TYPES:
        raise ValueError(f"unknown model type: {model_type!r}")
    return MODEL_TYPES[model_type].from_dict(payload)
