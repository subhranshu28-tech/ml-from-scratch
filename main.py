#!/usr/bin/env python3
"""Command-line entry point for ml-from-scratch."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from ml.data import (
    generate_clusters,
    generate_linear,
    generate_logistic,
    load_csv,
)
from ml.metrics import accuracy, cluster_accuracy, confusion_matrix, rmse
from ml.models import KMeans, LinearRegression, LogisticRegression
from ml.persistence import load_model, save_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TARGETS = {"linear": "y", "logistic": "label", "kmeans": "label"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-from-scratch",
        description="Train and evaluate linear regression, logistic regression, and k-means.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a model on a numeric CSV.")
    train.add_argument("--model", choices=("linear", "logistic", "kmeans"), required=True)
    train.add_argument("--data", required=True, help="Training CSV path.")
    train.add_argument(
        "--target",
        default=None,
        help="Target/label column. Use 'none' for unlabeled k-means data.",
    )
    train.add_argument(
        "--features", default=None, help="Comma-separated feature columns (default: all others)."
    )
    train.add_argument("--epochs", type=int, default=None, help="GD epochs or k-means iterations.")
    train.add_argument("--lr", type=float, default=None, help="Gradient-descent learning rate.")
    train.add_argument("--k", type=int, default=3, help="Number of k-means clusters.")
    train.add_argument("--seed", type=int, default=7, help="Seed for k-means initialization.")
    train.add_argument("--out", default=None, help="Model JSON output path.")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a saved model on a CSV.")
    evaluate.add_argument("--model-file", required=True, help="Saved model JSON path.")
    evaluate.add_argument("--data", required=True, help="Evaluation CSV path.")
    evaluate.add_argument("--target", default=None, help="Override the target/label column.")
    evaluate.add_argument("--features", default=None, help="Comma-separated feature columns.")

    demo = subparsers.add_parser("demo", help="Train all models on generated data and print metrics.")
    demo.add_argument("--seed", type=int, default=7, help="Synthetic data seed.")
    return parser


def _resolve_target(value: str | None, model_name: str) -> str | None:
    target = DEFAULT_TARGETS[model_name] if value is None else value
    target = target.strip()
    if target.lower() in {"none", "-", ""}:
        return None
    return target


def _parse_features(value: str | None) -> list[str] | None:
    if value is None:
        return None
    features = [part.strip() for part in value.split(",") if part.strip()]
    if not features:
        raise ValueError("--features must name at least one column")
    return features


def cmd_train(args: argparse.Namespace) -> int:
    try:
        target = _resolve_target(args.target, args.model)
        X, y, _ = load_csv(args.data, target=target, features=_parse_features(args.features))

        if args.model == "kmeans":
            model = KMeans(
                n_clusters=args.k,
                max_iter=args.epochs if args.epochs is not None else 100,
                seed=args.seed,
            )
            model.fit(X)
            output = args.out or str(BASE_DIR / "data" / "kmeans_model.json")
            saved = save_model(model, output)
            print(f"Trained k-means with {args.k} cluster(s) on {len(X)} row(s)")
            print(f"Inertia: {model.inertia:.4f}")
            print(f"Model saved to {saved}")
            return 0

        if y is None:
            raise ValueError(f"model {args.model!r} requires a target column")
        if args.model == "linear":
            model = LinearRegression(
                learning_rate=args.lr if args.lr is not None else 0.05,
                epochs=args.epochs if args.epochs is not None else 1000,
            )
            model.fit(X, y)
            final_loss = model.loss_history[-1]
            metric = f"final training MSE: {final_loss:.6f}"
        else:
            model = LogisticRegression(
                learning_rate=args.lr if args.lr is not None else 0.1,
                epochs=args.epochs if args.epochs is not None else 800,
            )
            model.fit(X, y)
            final_loss = model.loss_history[-1]
            metric = f"final training log loss: {final_loss:.6f}"

        output = args.out or str(BASE_DIR / "data" / f"{args.model}_model.json")
        saved = save_model(model, output)
        print(f"Trained {args.model} on {len(X)} row(s) with {len(X[0])} feature(s)")
        print(metric)
        print(f"Model saved to {saved}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        model = load_model(args.model_file)
        model_name = "linear" if isinstance(model, LinearRegression) else (
            "logistic" if isinstance(model, LogisticRegression) else "kmeans"
        )
        target = _resolve_target(args.target, model_name)
        X, y, _ = load_csv(args.data, target=target, features=_parse_features(args.features))

        print(f"Model: {model_name} ({len(X[0])} feature(s), {len(X)} row(s))")
        if isinstance(model, LinearRegression):
            if y is None:
                raise ValueError("linear evaluation requires a target column")
            predictions = model.predict(X)
            print(f"RMSE: {rmse(y, predictions):.6f}")
            print(f"MSE:  {rmse(y, predictions) ** 2:.6f}")
        elif isinstance(model, LogisticRegression):
            if y is None:
                raise ValueError("logistic evaluation requires a target column")
            predictions = model.predict(X)
            print(f"Accuracy: {accuracy(y, predictions):.4f}")
            print("Confusion matrix [[TN, FP], [FN, TP]]:")
            print(f"  {confusion_matrix(y, predictions)}")
        else:
            labels = model.predict(X)
            print(f"Inertia on data: {model.inertia_on(X):.4f}")
            sizes = Counter(labels)
            print("Cluster sizes: " + ", ".join(f"{key}={sizes[key]}" for key in sorted(sizes)))
            if y is not None:
                print(f"Cluster accuracy (majority mapping): {cluster_accuracy(y, labels):.4f}")
            else:
                print("No labels supplied; accuracy skipped.")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_demo(args: argparse.Namespace) -> int:
    seed = args.seed
    print(f"ml-from-scratch demo: synthetic data, seed={seed}")
    print("Metrics below are training-set metrics, not benchmark results.\n")

    X, y = generate_linear(n=120, seed=seed, noise=0.5)
    linear = LinearRegression(learning_rate=0.05, epochs=1000).fit(X, y)
    linear_predictions = linear.predict(X)
    print("Linear regression: y = 2.5x - 1.2 + noise")
    print(f"  training RMSE: {rmse(y, linear_predictions):.4f}")
    print(f"  learned slope: {linear.weights[0]:.4f}  intercept: {linear.bias:.4f}")
    print("  true slope: 2.5000  intercept: -1.2000\n")

    X, y = generate_logistic(n=200, seed=seed)
    logistic = LogisticRegression(learning_rate=0.1, epochs=800).fit(X, y)
    logistic_predictions = logistic.predict(X)
    print("Logistic regression: two Gaussian blobs")
    print(f"  training accuracy: {accuracy(y, logistic_predictions):.4f}")
    print(f"  confusion [[TN, FP], [FN, TP]]: {confusion_matrix(y, logistic_predictions)}\n")

    X, y = generate_clusters(n=150, k=3, seed=seed)
    kmeans = KMeans(n_clusters=3, max_iter=100, seed=seed).fit(X)
    print("K-means: three Gaussian clusters")
    print(f"  inertia: {kmeans.inertia:.4f}")
    print(f"  cluster accuracy (majority mapping): {cluster_accuracy(y, kmeans.labels_):.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    if args.command == "demo":
        return cmd_demo(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
