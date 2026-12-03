import tempfile
import unittest
from pathlib import Path

from ml.data import generate_clusters, generate_logistic
from ml.metrics import accuracy, cluster_accuracy, rmse
from ml.models import KMeans, LinearRegression, LogisticRegression
from ml.persistence import load_model, save_model

LINE_X = [[-2.0], [-1.0], [0.0], [1.0], [2.0]]
LINE_Y = [3.0 * row[0] - 2.0 for row in LINE_X]


class LinearRegressionTests(unittest.TestCase):
    def test_converges_on_noiseless_line(self):
        model = LinearRegression(learning_rate=0.05, epochs=1000).fit(LINE_X, LINE_Y)
        self.assertAlmostEqual(model.weights[0], 3.0, places=6)
        self.assertAlmostEqual(model.bias, -2.0, places=6)
        self.assertLess(rmse(LINE_Y, model.predict(LINE_X)), 1e-6)
        self.assertEqual(len(model.loss_history), 1000)
        self.assertLess(model.loss_history[-1], model.loss_history[0])

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            LinearRegression(learning_rate=0, epochs=10)
        with self.assertRaises(ValueError):
            LinearRegression(learning_rate=0.1, epochs=0)
        with self.assertRaises(ValueError):
            LinearRegression().fit([], [])
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1, 2], [3]], [1, 2])
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1], [2]], [1])
        with self.assertRaises(RuntimeError):
            LinearRegression().predict([[1.0]])

    def test_predict_checks_feature_count(self):
        model = LinearRegression(epochs=10).fit(LINE_X, LINE_Y)
        with self.assertRaises(ValueError):
            model.predict([[1.0, 2.0]])


class LogisticRegressionTests(unittest.TestCase):
    def test_separable_data_converges(self):
        X = [[-2.0], [-1.2], [-0.5], [0.5], [1.2], [2.0]]
        y = [0, 0, 0, 1, 1, 1]
        model = LogisticRegression(learning_rate=0.5, epochs=1000).fit(X, y)
        predictions = model.predict(X)
        self.assertEqual(accuracy(y, predictions), 1.0)
        probabilities = model.predict_proba(X)
        self.assertLess(max(probabilities[:3]), 0.1)
        self.assertGreater(min(probabilities[3:]), 0.9)
        self.assertGreater(model.weights[0], 0)

    def test_generated_blobs_are_learned(self):
        X, y = generate_logistic(n=120, seed=5)
        model = LogisticRegression(epochs=600).fit(X, y)
        self.assertGreaterEqual(accuracy(y, model.predict(X)), 0.95)

    def test_binary_labels_required(self):
        with self.assertRaises(ValueError):
            LogisticRegression().fit([[0.0], [1.0]], [0, 2])

    def test_unfitted_predict_raises(self):
        with self.assertRaises(RuntimeError):
            LogisticRegression().predict([[1.0]])


class KMeansTests(unittest.TestCase):
    def setUp(self):
        self.X = [
            [0.0, 0.0], [0.2, 0.0], [0.1, 0.1],
            [10.0, 10.0], [10.2, 10.0], [9.9, 10.1],
            [20.0, 0.0], [20.2, 0.0], [19.9, 0.1],
        ]

    def test_three_separated_clusters_are_found(self):
        model = KMeans(n_clusters=3, seed=7).fit(self.X)
        labels = model.labels_
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[0], labels[2])
        self.assertEqual(labels[3], labels[4])
        self.assertEqual(labels[3], labels[5])
        self.assertEqual(labels[6], labels[7])
        self.assertEqual(labels[6], labels[8])
        self.assertEqual(len({labels[0], labels[3], labels[6]}), 3)
        self.assertLess(model.inertia, 1.0)
        self.assertLess(model.inertia_on(self.X), 1.0)

    def test_same_seed_is_deterministic(self):
        first = KMeans(n_clusters=3, seed=11).fit(self.X)
        second = KMeans(n_clusters=3, seed=11).fit(self.X)
        self.assertEqual(first.labels_, second.labels_)
        self.assertEqual(first.centers, second.centers)
        self.assertAlmostEqual(first.inertia, second.inertia)

    def test_generated_clusters_have_high_purity(self):
        X, y = generate_clusters(n=90, k=3, seed=3)
        model = KMeans(n_clusters=3, seed=3).fit(X)
        self.assertGreaterEqual(cluster_accuracy(y, model.labels_), 0.9)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            KMeans(n_clusters=0)
        with self.assertRaises(ValueError):
            KMeans(max_iter=0)
        with self.assertRaises(ValueError):
            KMeans(n_clusters=4).fit([[0.0], [1.0]])
        with self.assertRaises(RuntimeError):
            KMeans().predict([[1.0]])


class PersistenceTests(unittest.TestCase):
    def test_linear_roundtrip(self):
        model = LinearRegression(learning_rate=0.05, epochs=200).fit(LINE_X, LINE_Y)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nested" / "linear.json"
            save_model(model, path)
            loaded = load_model(path)
        self.assertIsInstance(loaded, LinearRegression)
        self.assertEqual(loaded.weights, model.weights)
        self.assertEqual(loaded.bias, model.bias)
        self.assertEqual(loaded.predict(LINE_X), model.predict(LINE_X))

    def test_kmeans_roundtrip(self):
        X = [[0.0], [0.1], [10.0], [10.1]]
        model = KMeans(n_clusters=2, seed=3).fit(X)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "kmeans.json"
            save_model(model, path)
            loaded = load_model(path)
        self.assertIsInstance(loaded, KMeans)
        self.assertEqual(loaded.centers, model.centers)
        self.assertEqual(loaded.predict(X), model.predict(X))

    def test_unknown_model_type_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unknown.json"
            path.write_text('{"type": "svm"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model(path)


if __name__ == "__main__":
    unittest.main()
