import tempfile
import unittest
from pathlib import Path

from ml.data import generate_clusters, generate_linear, generate_logistic, load_csv

BASE = Path(__file__).resolve().parents[1]


class LoadCsvTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_loads_all_features_and_target(self):
        path = self._write("data.csv", "x1,x2,y\n1,2,5\n3,4,11\n")
        X, y, features = load_csv(path, target="y")
        self.assertEqual(features, ["x1", "x2"])
        self.assertEqual(X, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(y, [5.0, 11.0])

    def test_feature_subset_and_no_target(self):
        path = self._write("data.csv", "x,y,z\n1,2,3\n4,5,6\n")
        X, y, features = load_csv(path, target=None, features=["z", "x"])
        self.assertEqual(features, ["z", "x"])
        self.assertEqual(X, [[3.0, 1.0], [6.0, 4.0]])
        self.assertIsNone(y)

    def test_missing_target_column_raises(self):
        path = self._write("data.csv", "x,y\n1,2\n")
        with self.assertRaises(ValueError):
            load_csv(path, target="label")

    def test_missing_feature_column_raises(self):
        path = self._write("data.csv", "x,y\n1,2\n")
        with self.assertRaises(ValueError):
            load_csv(path, target="y", features=["missing"])

    def test_non_numeric_and_blank_values_name_the_line(self):
        path = self._write("data.csv", "x,y\n1,2\n3,oops\n")
        with self.assertRaisesRegex(ValueError, r":3:"):
            load_csv(path, target="y")
        blank = self._write("blank.csv", "x,y\n1,\n")
        with self.assertRaisesRegex(ValueError, r":2:"):
            load_csv(blank, target="y")

    def test_empty_data_raises(self):
        path = self._write("empty.csv", "x,y\n")
        with self.assertRaises(ValueError):
            load_csv(path, target="y")

    def test_sample_csvs_are_loadable(self):
        X, y, features = load_csv(BASE / "data" / "linear_sample.csv", target="y")
        self.assertEqual((len(X), len(y), features), (40, 40, ["x"]))
        X, y, features = load_csv(BASE / "data" / "logistic_sample.csv", target="label")
        self.assertEqual((len(X), len(y), features), (60, 60, ["x1", "x2"]))
        X, y, features = load_csv(BASE / "data" / "clusters_sample.csv", target="label")
        self.assertEqual((len(X), len(y), features), (60, 60, ["x1", "x2"]))


class GeneratorTests(unittest.TestCase):
    def test_linear_generation_is_deterministic(self):
        first = generate_linear(n=20, seed=4, noise=0.2)
        second = generate_linear(n=20, seed=4, noise=0.2)
        self.assertEqual(first, second)
        self.assertNotEqual(first, generate_linear(n=20, seed=5, noise=0.2))
        self.assertEqual(len(first[0]), 20)
        self.assertEqual(len(first[0][0]), 1)

    def test_logistic_generation_is_balanced_and_separated(self):
        X, y = generate_logistic(n=100, seed=2)
        self.assertEqual(len(X), 100)
        self.assertEqual(len(X[0]), 2)
        self.assertEqual(sum(y), 50)
        self.assertTrue(all(label in (0.0, 1.0) for label in y))
        class_zero = [point for point, label in zip(X, y) if label == 0]
        class_one = [point for point, label in zip(X, y) if label == 1]
        self.assertLess(sum(p[0] for p in class_zero) / len(class_zero), 0)
        self.assertGreater(sum(p[0] for p in class_one) / len(class_one), 0)

    def test_cluster_generation_labels_and_validation(self):
        X, y = generate_clusters(n=30, k=3, seed=1)
        self.assertEqual(len(X), 30)
        self.assertEqual(sorted(set(y)), [0.0, 1.0, 2.0])
        self.assertEqual(generate_clusters(n=30, k=3, seed=1), (X, y))
        with self.assertRaises(ValueError):
            generate_clusters(n=10, k=0)
        with self.assertRaises(ValueError):
            generate_clusters(n=0)
        with self.assertRaises(ValueError):
            generate_linear(n=0)


if __name__ == "__main__":
    unittest.main()
