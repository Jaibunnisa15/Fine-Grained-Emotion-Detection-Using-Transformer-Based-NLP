"""
Tests for the evaluation module.

These tests use tiny hand-made label lists to verify that the metric functions
are wired up correctly. They do NOT measure the transformer model.
"""

import unittest

from src import evaluation as ev


class FakeClassifier:
    """Minimal stand-in used ONLY to test the plumbing of evaluate_classifier."""

    labels = ["joy", "sadness"]

    def predict_labels(self, texts):
        return ["joy" for _ in texts]


class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions(self):
        result = ev.evaluate_predictions(["joy", "sadness"], ["joy", "sadness"])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["f1_macro"], 1.0)
        self.assertEqual(result["confusion_matrix"].values.tolist(), [[1, 0], [0, 1]])

    def test_known_values(self):
        # 3 of 4 correct -> accuracy 0.75
        result = ev.evaluate_predictions(
            ["joy", "joy", "sadness", "sadness"], ["joy", "joy", "sadness", "joy"]
        )
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertEqual(result["n_samples"], 4)

    def test_labels_are_case_insensitive(self):
        result = ev.evaluate_predictions(["Joy"], ["joy"])
        self.assertEqual(result["accuracy"], 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ev.evaluate_predictions(["joy"], ["joy", "sadness"])

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            ev.evaluate_predictions([], [])

    def test_evaluate_classifier_reports_unsupported_labels(self):
        result = ev.evaluate_classifier(
            FakeClassifier(), ["a", "b", "c"], ["joy", "sadness", "love"]
        )
        self.assertEqual(result["unsupported_labels"], ["love"])
        self.assertAlmostEqual(result["accuracy"], 1 / 3)

    def test_evaluate_classifier_no_label_overlap_raises(self):
        with self.assertRaises(ValueError):
            ev.evaluate_classifier(FakeClassifier(), ["a"], ["disgust"])


if __name__ == "__main__":
    unittest.main()
