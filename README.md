# ml-from-scratch

Classic machine-learning algorithms implemented from first principles in plain
Python: linear regression, logistic regression, k-means, and the metrics you
need to judge them. No NumPy, no scikit-learn, no network, no hidden magic — just
gradient descent, a sigmoid, squared distances, and JSON model files.

## Problem it solves

Most ML tutorials hide the algorithm behind `.fit()` and a library import. This
project is a compact, inspectable reference for learners and interview prep: you
can read every gradient, run a deterministic demo, train on a small CSV, inspect
the learned weights, and evaluate with hand-checkable metrics. It is also useful
as a dependency-free baseline in constrained environments (CI, embedded, offline
laptops) where installing a scientific stack is undesirable.

## Features

- **Linear regression** with full-batch gradient descent on mean squared error.
- **Logistic regression** with gradient descent on binary cross-entropy.
- **K-means** with Lloyd's algorithm and seeded k-means++ initialization.
- **Metrics**: RMSE, accuracy, binary confusion matrix, and cluster accuracy by
  majority mapping.
- Numeric CSV loader with feature selection and line-numbered errors.
- Deterministic synthetic datasets (`generate_linear`, `generate_logistic`,
  `generate_clusters`) with fixed seeds.
- `train` / `evaluate` CLI plus a `demo` that trains all three models.
- JSON model persistence that is easy to inspect.
- 32 standard-library tests, including convergence on noiseless data.

## Stack

Python 3.10+ (tested on 3.14), standard library only: `math`, `random`, `csv`,
`json`, `argparse`, `collections`, `pathlib`, `unittest`.

## Quickstart

Run from this directory. The demo uses generated data with a fixed seed, so the
numbers below are reproducible.

```console
$ python3 main.py demo
ml-from-scratch demo: synthetic data, seed=7
Metrics below are training-set metrics, not benchmark results.

Linear regression: y = 2.5x - 1.2 + noise
  training RMSE: 0.5116
  learned slope: 2.5025  intercept: -1.2010
  true slope: 2.5000  intercept: -1.2000

Logistic regression: two Gaussian blobs
  training accuracy: 1.0000
  confusion [[TN, FP], [FN, TP]]: [[100, 0], [0, 100]]

K-means: three Gaussian clusters
  inertia: 110.8059
  cluster accuracy (majority mapping): 1.0000
```

Train on the committed CSV samples and evaluate the saved models:

```console
$ python3 main.py train --model linear --data data/linear_sample.csv
Trained linear on 40 row(s) with 1 feature(s)
final training MSE: 0.167170
Model saved to /path/to/ml-from-scratch/data/linear_model.json

$ python3 main.py evaluate --model-file data/linear_model.json --data data/linear_sample.csv
Model: linear (1 feature(s), 40 row(s))
RMSE: 0.408865
MSE:  0.167170

$ python3 main.py train --model logistic --data data/logistic_sample.csv
Trained logistic on 60 row(s) with 2 feature(s)
final training log loss: 0.011443
Model saved to /path/to/ml-from-scratch/data/logistic_model.json

$ python3 main.py evaluate --model-file data/logistic_model.json --data data/logistic_sample.csv
Model: logistic (2 feature(s), 60 row(s))
Accuracy: 1.0000
Confusion matrix [[TN, FP], [FN, TP]]:
  [[30, 0], [0, 30]]

$ python3 main.py train --model kmeans --data data/clusters_sample.csv
Trained k-means with 3 cluster(s) on 60 row(s)
Inertia: 37.5841
Model saved to /path/to/ml-from-scratch/data/kmeans_model.json

$ python3 main.py evaluate --model-file data/kmeans_model.json --data data/clusters_sample.csv
Model: kmeans (2 feature(s), 60 row(s))
Inertia on data: 37.5841
Cluster sizes: 0=20, 1=20, 2=20
Cluster accuracy (majority mapping): 1.0000
```

These are **training-set** metrics on small synthetic/sample datasets. They show
that the implementations learn these easy problems; they are not benchmark
results and say nothing about generalization. `*_model.json` files are generated
and gitignored.

## Architecture

```
main.py                Thin CLI: train / evaluate / demo
ml/
  data.py              CSV loader + seeded synthetic data generators
  models.py            LinearRegression, LogisticRegression, KMeans
  metrics.py           RMSE, accuracy, confusion matrix, cluster accuracy
  persistence.py       JSON save/load with model-type dispatch
data/
  linear_sample.csv    40 rows, columns x,y (seed 11)
  logistic_sample.csv  60 rows, columns x1,x2,label (seed 11)
  clusters_sample.csv  60 rows, columns x1,x2,label (seed 11)
  *_model.json         Generated models (gitignored)
tests/
  test_models.py       Convergence, clustering, validation, persistence
  test_metrics.py      Hand-computed metric examples
  test_data.py         CSV loading, errors, generator determinism
```

The CLI is intentionally thin. Everything is importable:

```python
from ml import LinearRegression, rmse, generate_linear

X, y = generate_linear(n=50, seed=1, noise=0.0)
model = LinearRegression(learning_rate=0.05, epochs=1000).fit(X, y)
print(model.weights, model.bias, rmse(y, model.predict(X)))
```

## The math

### Linear regression

Model: `ŷ = w·x + b`. Loss: `MSE = (1/n) Σ (ŷᵢ − yᵢ)²`.

Batch gradients:

```
∂MSE/∂wⱼ = (2/n) Σ (ŷᵢ − yᵢ) xᵢⱼ
∂MSE/∂b  = (2/n) Σ (ŷᵢ − yᵢ)
```

Each epoch performs one full-batch update for every weight and the bias.

### Logistic regression

Model: `p = σ(w·x + b)`, where `σ(z) = 1 / (1 + e^{−z})`.
Loss: binary cross-entropy `−(1/n) Σ [y log p + (1−y) log(1−p)]`.

Batch gradients:

```
∂L/∂wⱼ = (1/n) Σ (pᵢ − yᵢ) xᵢⱼ
∂L/∂b  = (1/n) Σ (pᵢ − yᵢ)
```

Prediction uses a 0.5 probability threshold. Labels must be exactly 0 or 1.

### K-means

Objective: minimize `Σᵢ minₖ ||xᵢ − μₖ||²` (inertia). Initialization is seeded
k-means++: choose one point at random, then choose each next center with
probability proportional to squared distance from the nearest chosen center.
Lloyd iterations assign each point to its nearest center and recompute centers as
cluster means. Empty clusters are re-seeded with the point farthest from its
current center. The same seed gives identical results.

### Metrics

- `RMSE = sqrt(mean((y − ŷ)²))`
- `accuracy = correct / n`
- `confusion_matrix` returns `[[TN, FP], [FN, TP]]` for binary labels.
- `cluster_accuracy` maps each cluster id to its majority true label, then
  computes accuracy. Cluster ids are arbitrary, so this is a sanity check, not
  an optimal one-to-one assignment.

## CLI reference

```
python3 main.py train --model {linear,logistic,kmeans} --data PATH
                     [--target NAME|none] [--features a,b]
                     [--epochs N] [--lr F] [--k N] [--seed N] [--out PATH]
python3 main.py evaluate --model-file PATH --data PATH
                     [--target NAME|none] [--features a,b]
python3 main.py demo [--seed N]
python3 main.py --help
```

- Default targets: `y` for linear, `label` for logistic and k-means.
  `--target none` treats every column as a feature (useful for unlabeled k-means).
- Defaults: linear `lr=0.05, epochs=1000`; logistic `lr=0.1, epochs=800`;
  k-means `k=3, max_iter=100, seed=7`.
- `--features` selects and orders columns; otherwise all non-target columns are used.
- `--out` defaults to `data/<model>_model.json`.
- Evaluation for k-means prints inertia and cluster sizes; accuracy is printed
  only when a label column is available.

## Tests

```console
$ python3 -m unittest discover -s tests -v
...
Ran 32 tests in 0.326s

OK
```

Coverage includes: convergence to `w=3, b=−2` on noiseless data, logistic
separation, clustering of three well-separated groups, seeded determinism,
hand-computed metrics, malformed CSV errors, and JSON round-trips. Tests use
`tempfile.TemporaryDirectory`; generated models never land in the project `data/`
directory.

## Limitations and next steps

- **Educational, not production.** Full-batch gradient descent is O(n·d) per
  epoch and has no mini-batching, momentum, Adam, regularization, or early
  stopping. There is no feature standardization, so large-scale features may
  need a much smaller learning rate or diverge.
- **Training metrics only.** The demo and CSV quickstart evaluate on the same
  rows used for fitting. Add a deterministic train/test split and cross-validation
  before drawing any generalization conclusions.
- **Binary and linear by design.** Logistic regression handles two classes only;
  k-means assumes roughly spherical, similarly sized clusters and can settle in
  local optima (seeds make runs reproducible, not globally optimal).
- **Numerical edges.** Probabilities are clipped at `1e-12` for log loss; extreme
  feature magnitudes or learning rates can still produce `inf`/divergence.
- **No GPU, no sparse data.** Suitable for learning and small tabular datasets.
  Next steps: standardization, mini-batch SGD, L2 regularization, multiclass
  softmax, and a true holdout evaluation harness.
