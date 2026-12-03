import math
import unittest

from ml.metrics import accuracy, cluster_accuracy, confusion_matrix, rmse


class MetricsTests(unittest.TestCase):
    def test_rmse_hand_computed(self):
        # errors 0, 0, -2 -> sqrt(4/3)
        self.assertAlmostEqual(rmse([1, 2, 3], [1, 2, 5]), math.sqrt(4 / 3))

    def test_rmse_zero_for_perfect_predictions(self):
        self.assertEqual(rmse([2.5, -1.0], [2.5, -1.0]), 0.0)

    def test_accuracy_hand_computed(self):
        self.assertAlmostEqual(accuracy([0, 1, 1, 0], [0, 1, 0, 0]), 3 / 4)

    def test_confusion_matrix_hand_computed(self):
        matrix = confusion_matrix([0, 1, 1, 0, 1], [0, 1, 0, 0, 1])
        # true 0: two correct; true 1: two correct, one false negative
        self.assertEqual(matrix, [[2, 0], [1, 2]])
        self.assertAlmostEqual(accuracy([0, 1, 1, 0, 1], [0, 1, 0, 0, 1]), 4 / 5)

    def test_confusion_matrix_rejects_non_binary_labels(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0, 2], [0, 2])

    def test_cluster_accuracy_uses_majority_mapping(self):
        # Cluster 2 -> label 0, cluster 0 -> label 1.
        self.assertEqual(cluster_accuracy([0, 0, 1, 1], [2, 2, 0, 0]), 1.0)
        self.assertAlmostEqual(cluster_accuracy([0, 0, 1, 1], [0, 0, 0, 0]), 0.5)

    def test_mismatched_lengths_raise(self):
        for metric in (rmse, accuracy, confusion_matrix, cluster_accuracy):
            with self.assertRaises(ValueError, msg=metric.__name__):
                metric([1, 2], [1])

    def test_empty_inputs_raise(self):
        for metric in (rmse, accuracy, confusion_matrix, cluster_accuracy):
            with self.assertRaises(ValueError, msg=metric.__name__):
                metric([], [])


if __name__ == "__main__":
    unittest.main()
