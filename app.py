"""Flask application for transformer-based emotion detection."""

from __future__ import annotations

import io
import json
import logging
import math

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

from model_utils import (
    DEFAULT_MODEL_ID,
    ModelLoadError,
    get_classifier,
)
from src import data_processing as dp

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = dp.MAX_CSV_BYTES + 64 * 1024
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "The upload is too large. CSV files must be 5 MB or smaller."}), 413


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object containing a text field."}), 400

    try:
        text, truncated = dp.validate_single_text(data.get("text", ""))
    except dp.DataValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        classifier = get_classifier()
        probabilities = classifier.probabilities_for_text(text)
    except ModelLoadError as exc:
        logger.error("Emotion model could not be loaded: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Emotion prediction failed")
        return jsonify({"error": "Prediction failed. Please try again."}), 500

    scores = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    emotion, confidence = scores[0]
    score_rows = [
        {"label": label, "percentage": round(probability * 100, 2)}
        for label, probability in scores
    ]
    return jsonify(
        {
            "dominant_emotion": emotion,
            "confidence": round(confidence * 100, 2),
            "scores": score_rows,
            "top_three": score_rows[:3],
            "word_count": len(text.split()),
            "character_count": len(text),
            "truncated": truncated,
        }
    )


@app.route("/api/batch", methods=["POST"])
def analyze_batch():
    try:
        if request.is_json:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return jsonify({"error": "Send a JSON object containing a texts field."}), 400
            texts = data.get("texts", [])
            if not isinstance(texts, list):
                return jsonify({"error": "The texts field must be a list of sentences."}), 400
            prepared, stats = dp.prepare_text_list(texts)
        else:
            uploaded = request.files.get("csv_file")
            if uploaded is not None and uploaded.filename:
                frame = dp.read_csv_bytes(uploaded.read())
                prepared, stats = dp.prepare_csv_texts(frame, dp.DEFAULT_TEXT_COLUMN)
            else:
                raw_text = request.form.get("texts", "")
                prepared, stats = dp.prepare_text_list(dp.split_lines(raw_text))
    except dp.DataValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        classifier = get_classifier()
        results = classifier.predict_dataframe(prepared["text"].tolist())
    except ModelLoadError as exc:
        logger.error("Emotion model could not be loaded: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Batch emotion prediction failed")
        return jsonify({"error": "Batch prediction failed. Please try again."}), 500

    results.insert(0, "row", prepared["row"].to_numpy())
    counts = results["predicted_emotion"].value_counts().to_dict()
    distribution = {label: int(counts.get(label, 0)) for label in classifier.labels}
    return jsonify(
        {
            "rows": results.to_dict(orient="records"),
            "distribution": distribution,
            "total": len(results),
            "stats": stats,
        }
    )


@app.route("/api/download/csv", methods=["POST"])
def download_batch_csv():
    raw_rows = request.form.get("rows", "")
    try:
        rows = json.loads(raw_rows)
    except json.JSONDecodeError:
        return jsonify({"error": "The CSV export data is invalid."}), 400

    columns = ["row", "text", "predicted_emotion", "confidence_percent"]
    if not isinstance(rows, list) or not rows or len(rows) > dp.MAX_ROWS:
        return jsonify({"error": "No valid batch results are available to export."}), 400

    safe_rows = []
    for item in rows:
        if not isinstance(item, dict) or any(column not in item for column in columns):
            return jsonify({"error": "The CSV export data is invalid."}), 400
        try:
            row_number = int(item["row"])
            confidence = float(item["confidence_percent"])
        except (TypeError, ValueError, OverflowError):
            return jsonify({"error": "The CSV export data is invalid."}), 400
        if (
            row_number < 1
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 100
            or not isinstance(item["text"], str)
            or not isinstance(item["predicted_emotion"], str)
        ):
            return jsonify({"error": "The CSV export data is invalid."}), 400
        safe_rows.append(
            {
                "row": row_number,
                "text": item["text"],
                "predicted_emotion": item["predicted_emotion"],
                "confidence_percent": confidence,
            }
        )

    csv_bytes = dp.dataframe_to_csv_bytes(pd.DataFrame(safe_rows, columns=columns))
    return send_file(
        io.BytesIO(csv_bytes),
        mimetype="text/csv",
        as_attachment=True,
        download_name="emotion_results.csv",
    )


if __name__ == "__main__":
    print("Fine-Grained Emotion Detection — http://127.0.0.1:5000")
    app.run(debug=False, host="127.0.0.1", port=5000)
