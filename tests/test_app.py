"""Flask endpoint tests using a deterministic stand-in for model inference."""

import unittest
from unittest.mock import patch

import pandas as pd

import app


class FakeClassifier:
    labels = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

    def probabilities_for_text(self, _text):
        return {
            "anger": 0.02,
            "disgust": 0.01,
            "fear": 0.04,
            "joy": 0.72,
            "neutral": 0.03,
            "sadness": 0.12,
            "surprise": 0.06,
        }

    def predict_dataframe(self, texts):
        return pd.DataFrame(
            {
                "text": texts,
                "predicted_emotion": ["joy"] * len(texts),
                "confidence_percent": [72.0] * len(texts),
            }
        )

class EmotionApiTests(unittest.TestCase):
    def setUp(self):
        app.app.config["TESTING"] = True
        self.client = app.app.test_client()
        self.classifier_patch = patch("app.get_classifier", return_value=FakeClassifier())
        self.classifier_patch.start()
        self.addCleanup(self.classifier_patch.stop)

    def test_dashboard_and_assets_are_available(self):
        dashboard = self.client.get("/")
        stylesheet = self.client.get("/static/css/style.css")
        script = self.client.get("/static/js/script.js")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn(b"Fine-Grained Emotion", dashboard.data)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertEqual(script.status_code, 200)
        dashboard.close()
        stylesheet.close()
        script.close()

    def test_single_text_returns_sorted_scores_and_statistics(self):
        response = self.client.post("/api/analyze", json={"text": "I am so happy today!"})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["confidence"], 72.0)
        self.assertEqual(len(result["scores"]), 7)
        self.assertEqual(result["scores"][0]["label"], "joy")
        self.assertEqual(
            [score["percentage"] for score in result["scores"]],
            sorted((score["percentage"] for score in result["scores"]), reverse=True),
        )
        self.assertEqual(result["word_count"], 5)

    def test_empty_and_malformed_requests_are_rejected(self):
        empty = self.client.post("/api/analyze", json={"text": "  "})
        malformed = self.client.post("/api/analyze", data="{", content_type="application/json")
        self.assertEqual(empty.status_code, 400)
        self.assertIn("error", empty.get_json())
        self.assertEqual(malformed.status_code, 400)

    def test_batch_json_returns_predictions_and_all_label_counts(self):
        response = self.client.post(
            "/api/batch", json={"texts": ["I feel great", "The update ships tomorrow"]}
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["total"], 2)
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["distribution"]["joy"], 2)
        self.assertEqual(len(result["distribution"]), 7)

    def test_batch_csv_requires_a_text_column(self):
        response = self.client.post(
            "/api/batch",
            data={"csv_file": (self._csv_file("comment\nHello there\n"), "texts.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("text", response.get_json()["error"])

    def test_batch_csv_with_text_column_returns_predictions(self):
        response = self.client.post(
            "/api/batch",
            data={"csv_file": (self._csv_file("text\nI am glad\nA plain status update\n"), "texts.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["rows"][0]["text"], "I am glad")
        self.assertEqual(result["rows"][1]["predicted_emotion"], "joy")

    def test_batch_csv_download_is_attachment_and_neutralizes_formulas(self):
        response = self.client.post(
            "/api/download/csv",
            data={
                "rows": (
                    '[{"row":1,"text":"=SUM(1,1)","predicted_emotion":"joy",'
                    '"confidence_percent":98.5}]'
                )
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["Content-Disposition"])
        self.assertIn(b"'=SUM(1,1)", response.data)

    def test_batch_csv_download_rejects_invalid_rows(self):
        response = self.client.post("/api/download/csv", data={"rows": "not-json"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    @staticmethod
    def _csv_file(contents):
        from io import BytesIO

        return BytesIO(contents.encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
