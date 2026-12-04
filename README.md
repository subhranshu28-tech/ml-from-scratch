# ML from Scratch

**Linear regression, logistic regression, and k-means implemented in pure Python — with metrics, JSON persistence, and a CLI.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Runtime dependencies](https://img.shields.io/badge/runtime%20deps-stdlib-2ea44f)
![Tests](https://img.shields.io/badge/tests-unittest-4c1)

A learning-oriented machine-learning toolkit with no NumPy, no scikit-learn, and no hidden magic. Each model is written from the math up using plain Python lists, trained with gradient descent or Lloyd's algorithm, and evaluated with metrics implemented in the same style. It is meant to make the mechanics readable, not to replace a production ML library.

## Models

| Model | Training | Metrics |
| --- | --- | --- |
| `LinearRegression` | Batch gradient descent on MSE | RMSE, MSE, learned weights/bias |
| `LogisticRegression` | Gradient descent on log loss | Accuracy, confusion matrix |
| `KMeans` | Lloyd's algorithm with seeded initialization | Inertia, cluster sizes, majority-mapped accuracy |

## Quick start

Requires **Python 3.10+**. There are no third-party packages to install.

```bash
# Train all three models on generated data and print metrics
python3 main.py demo

# Train on the bundled samples
python3 main.py train --model linear   --data data/linear_sample.csv
python3 main.py train --model logistic --data data/logistic_sample.csv
python3 main.py train --model kmeans   --data data/clusters_sample.csv
```

Models are saved as JSON under `data/` by default.

## CLI reference

```text
python3 main.py train --model {linear,logistic,kmeans} --data CSV [options]
python3 main.py evaluate --model-file MODEL.json --data CSV [options]
python3 main.py demo [--seed N]
```

Train options:

| Option | Default | Description |
| --- | --- | --- |
| `--target` | `y` / `label` | Label column; use `none` for unlabeled k-means |
| `--features` | all others | Comma-separated feature columns |
| `--epochs` | model-specific | Gradient-descent epochs or k-means iterations |
| `--lr` | model-specific | Learning rate |
| `--k` | `3` | Number of clusters |
| `--seed` | `7` | K-means initialization seed |
| `--out` | `data/<model>_model.json` | Output path |

```bash
# Evaluate a saved model
python3 main.py evaluate \
  --model-file data/logistic_model.json \
  --data data/logistic_sample.csv
```

## Bundled data

| File | Columns | Use |
| --- | --- | --- |
| `data/linear_sample.csv` | `x, y` | Linear regression |
| `data/logistic_sample.csv` | `x1, x2, label` | Binary classification |
| `data/clusters_sample.csv` | `x1, x2, label` | Clustering (labels are optional for training) |

CSV inputs must be numeric apart from the target/label column.

## Project layout

```
ml-from-scratch/
├── main.py              # CLI: train, evaluate, demo
├── ml/
│   ├── models.py        # LinearRegression, LogisticRegression, KMeans
│   ├── metrics.py       # RMSE, accuracy, confusion matrix, cluster accuracy
│   ├── data.py          # CSV loading + synthetic data generators
│   └── persistence.py   # JSON save/load
├── data/                # Sample CSVs and saved models
└── tests/               # unittest suites
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```

The tests cover the models, metrics, data loading, and JSON round-tripping.

## Notes and limitations

- Reported metrics are **training-set** metrics unless you evaluate on a separate CSV.
- The implementations favor clarity over speed: no vectorization, no regularization, and no mini-batching.
- K-means uses a fixed seed for reproducibility but still assumes roughly spherical, similarly sized clusters.
- Inputs are expected to be numeric and reasonably scaled; there is no automatic feature normalization.

---

Part of [@subhranshu28-tech](https://github.com/subhranshu28-tech)'s project collection.
