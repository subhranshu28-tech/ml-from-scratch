"""ml-from-scratch: classic ML algorithms implemented with plain Python."""

from .data import (
    generate_clusters,
    generate_linear,
    generate_logistic,
    load_csv,
)
from .metrics import accuracy, cluster_accuracy, confusion_matrix, rmse
from .models import KMeans, LinearRegression, LogisticRegression
from .persistence import load_model, save_model

__all__ = [
    "KMeans",
    "LinearRegression",
    "LogisticRegression",
    "accuracy",
    "cluster_accuracy",
    "confusion_matrix",
    "generate_clusters",
    "generate_linear",
    "generate_logistic",
    "load_csv",
    "load_model",
    "rmse",
    "save_model",
]
