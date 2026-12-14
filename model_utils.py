"""Lazy, process-wide access to the pretrained emotion classifier."""

from __future__ import annotations

from threading import Lock

from src.emotion_model import (
    DEFAULT_MODEL_ID,
    EmotionClassifier,
    ModelLoadError,
)

_classifier: EmotionClassifier | None = None
_classifier_lock = Lock()


def get_classifier() -> EmotionClassifier:
    """Load the configured model once and reuse it for subsequent requests."""
    global _classifier
    if _classifier is None:
        with _classifier_lock:
            if _classifier is None:
                _classifier = EmotionClassifier(DEFAULT_MODEL_ID)
    return _classifier


__all__ = ["DEFAULT_MODEL_ID", "EmotionClassifier", "ModelLoadError", "get_classifier"]
