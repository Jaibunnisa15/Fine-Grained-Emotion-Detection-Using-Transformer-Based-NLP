"""
evaluation.py
-------------
Calculates REAL evaluation metrics (accuracy, precision, recall, F1, confusion
matrix) by comparing model predictions with human-provided labels.

Note the difference:
  * Confidence score = the model's probability for ONE prediction.
  * Accuracy / F1    = how often the model agrees with the labels of a whole
                       labeled dataset.
A high confidence does not guarantee a correct prediction.

No metric in this project is hard-coded. They are only computed from data you
provide. You can also run this file from the terminal:

    python -m src.evaluation --csv path\\to\\labeled_test.csv --text-col text --label-col label
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compare true labels with predicted labels.

    Returns a dictionary with:
        n_samples, accuracy,
        precision_macro, recall_macro, f1_macro,
        precision_weighted, recall_weighted, f1_weighted,
        report (per-class DataFrame), confusion_matrix (DataFrame)
    """
    y_true = [str(v).strip().lower() for v in y_true]
    y_pred = [str(v).strip().lower() for v in y_pred]

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate: no samples were provided.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Cannot evaluate: {len(y_true)} true labels but {len(y_pred)} predictions."
        )

    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    else:
        labels = [str(label).strip().lower() for label in labels]

    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_wt, r_wt, f_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).T.rename(columns={"support": "support (true count)"})

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true: {label}" for label in labels],
        columns=[f"pred: {label}" for label in labels],
    )

    return {
        "n_samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f_macro),
        "precision_weighted": float(p_wt),
        "recall_weighted": float(r_wt),
        "f1_weighted": float(f_wt),
        "report": report_df,
        "confusion_matrix": cm_df,
        "labels": labels,
    }


def evaluate_classifier(
    classifier: Any, texts: List[str], true_labels: List[str]
) -> Dict[str, Any]:
    """
    Run `classifier` (an EmotionClassifier) on `texts` and compare with `true_labels`.

    Extra keys added to the result:
        unsupported_labels - labels in the dataset that the model cannot predict
                             (they can never be predicted correctly)
    Raises ValueError when the dataset and the model share no labels at all.
    """
    true_labels = [str(v).strip().lower() for v in true_labels]
    model_labels = list(classifier.labels)

    unsupported = sorted(set(true_labels) - set(model_labels))
    if not set(true_labels) & set(model_labels):
        raise ValueError(
            "None of the labels in your dataset match the model's labels.\n"
            f"Dataset labels: {sorted(set(true_labels))}\n"
            f"Model labels:   {sorted(model_labels)}"
        )

    predictions = classifier.predict_labels(texts)
    # Use every label that appears anywhere so the matrix shows all mistakes.
    all_labels = sorted(set(true_labels) | set(predictions) | set(model_labels))
    results = evaluate_predictions(true_labels, predictions, labels=all_labels)
    results["unsupported_labels"] = unsupported
    return results


def plot_confusion_matrix(cm_df: pd.DataFrame):
    """Draw a confusion matrix heat-map and return the matplotlib Figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm_df.values, cmap="Blues")
    ax.set_xticks(range(len(cm_df.columns)))
    ax.set_yticks(range(len(cm_df.index)))
    ax.set_xticklabels([c.replace("pred: ", "") for c in cm_df.columns], rotation=45, ha="right")
    ax.set_yticklabels([i.replace("true: ", "") for i in cm_df.index])
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title("Confusion matrix")

    threshold = cm_df.values.max() / 2 if cm_df.values.size else 0
    for row in range(cm_df.shape[0]):
        for col in range(cm_df.shape[1]):
            value = cm_df.values[row, col]
            ax.text(
                col, row, str(value), ha="center", va="center",
                color="white" if value > threshold else "black", fontsize=9,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def _main() -> None:
    from src.data_processing import prepare_labeled_data, read_csv_bytes
    from src.emotion_model import DEFAULT_MODEL_ID, EmotionClassifier

    parser = argparse.ArgumentParser(description="Evaluate the emotion model on a labeled CSV.")
    parser.add_argument("--csv", required=True, help="Path to a labeled CSV file")
    parser.add_argument("--text-col", default="text", help="Name of the text column")
    parser.add_argument("--label-col", default="label", help="Name of the label column")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model id")
    args = parser.parse_args()

    with open(args.csv, "rb") as file:
        df = read_csv_bytes(file.read())
    data, stats = prepare_labeled_data(df, args.text_col, args.label_col)
    print(f"Evaluating {stats['valid']} labeled texts (skipped {stats['skipped']}).")

    classifier = EmotionClassifier(args.model)
    results = evaluate_classifier(classifier, data["text"].tolist(), data["label"].tolist())

    if results["unsupported_labels"]:
        print(f"WARNING: labels the model cannot predict: {results['unsupported_labels']}")
    print(f"\nAccuracy:           {results['accuracy']:.4f}")
    print(f"Macro precision:    {results['precision_macro']:.4f}")
    print(f"Macro recall:       {results['recall_macro']:.4f}")
    print(f"Macro F1:           {results['f1_macro']:.4f}")
    print(f"Weighted F1:        {results['f1_weighted']:.4f}")
    print("\nPer-class report:\n", results["report"].round(3).to_string())
    print("\nConfusion matrix:\n", results["confusion_matrix"].to_string())


if __name__ == "__main__":
    _main()
