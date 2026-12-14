"""
emotion_model.py
----------------
Loads a pretrained Hugging Face transformer and uses it to predict emotions.

How it works (short version):
  1. The tokenizer splits the text into sub-word tokens and converts them to IDs.
  2. The transformer encodes the tokens into a numeric representation.
  3. A classification layer outputs one raw score (logit) per emotion.
  4. Softmax turns the logits into probabilities that add up to 1.
  5. The emotion with the highest probability is the prediction, and that
     probability is shown as the "confidence".

IMPORTANT: Confidence is the model's own probability estimate. It is NOT a
measure of accuracy and not a guarantee about what a person really feels.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Display name -> Hugging Face model id. Both models are single-label classifiers
# (softmax), so their probabilities add up to 100%.
AVAILABLE_MODELS: Dict[str, str] = {
    "DistilRoBERTa - 7 emotions (j-hartmann)": "j-hartmann/emotion-english-distilroberta-base",
    "DistilBERT - 6 emotions (bhadresh-savani)": "bhadresh-savani/distilbert-base-uncased-emotion",
}
DEFAULT_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"

DEFAULT_MAX_TOKENS = 256   # tokens per text fed to the model (model limit is 512)
DEFAULT_BATCH_SIZE = 16


class ModelLoadError(RuntimeError):
    """Raised when the model or tokenizer cannot be loaded."""


class EmotionClassifier:
    """Wraps a pretrained emotion model + tokenizer for easy inference."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        except Exception as exc:  # network, disk, proxy or model-name problems
            raise ModelLoadError(
                f"Could not load the model '{model_id}'.\n\n"
                "The model is downloaded from Hugging Face the first time you use it "
                "(about 250-330 MB), so an internet connection is required once.\n"
                "How to fix it:\n"
                "  1. Check your internet connection (or proxy / VPN / firewall).\n"
                "  2. Make sure there is enough free disk space.\n"
                "  3. Re-run the app. Downloads are cached in "
                "'C:\\Users\\<you>\\.cache\\huggingface'.\n"
                "  4. If the cache is corrupted, delete the folder named after the "
                "model inside that cache and try again.\n\n"
                f"Technical details: {type(exc).__name__}: {exc}"
            ) from exc

        self.model.to(self.device)
        self.model.eval()  # inference mode: disables dropout

        # Use the model's REAL labels (never a hard-coded list).
        config = self.model.config
        self.labels: List[str] = [
            str(config.id2label[i]).lower() for i in range(config.num_labels)
        ]
        if all(label.startswith("label_") for label in self.labels):
            raise ModelLoadError(
                f"The model '{model_id}' does not define named emotion labels."
            )

        # Never feed more tokens than the model supports.
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", DEFAULT_MAX_TOKENS)
        self._token_limit = min(DEFAULT_MAX_TOKENS, int(tokenizer_limit))

    # ------------------------------------------------------------------
    def predict_proba(
        self,
        texts: List[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """
        Return an array of shape (len(texts), num_labels) with softmax probabilities.
        Column order matches self.labels.
        """
        if not texts:
            return np.zeros((0, len(self.labels)))

        all_probs: List[np.ndarray] = []
        total = len(texts)

        with torch.inference_mode():  # no gradients -> faster and uses less memory
            for start in range(0, total, batch_size):
                batch = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._token_limit,
                    return_tensors="pt",
                ).to(self.device)

                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs.cpu().numpy())

                if progress_callback is not None:
                    progress_callback(min(start + batch_size, total), total)

        return np.vstack(all_probs)

    def predict_labels(
        self, texts: List[str], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> List[str]:
        """Return only the predicted emotion label for each text."""
        probs = self.predict_proba(texts, batch_size=batch_size)
        return [self.labels[i] for i in probs.argmax(axis=1)]

    def probabilities_for_text(self, text: str) -> Dict[str, float]:
        """Return {emotion: probability} for one text (probabilities sum to 1)."""
        probs = self.predict_proba([text])[0]
        return {label: float(p) for label, p in zip(self.labels, probs)}

    def predict_dataframe(
        self,
        texts: List[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> pd.DataFrame:
        """
        Predict for many texts. Returns a DataFrame with the columns:
        text, predicted_emotion, confidence_percent.
        """
        probs = self.predict_proba(texts, batch_size, progress_callback)
        top_index = probs.argmax(axis=1)
        return pd.DataFrame(
            {
                "text": texts,
                "predicted_emotion": [self.labels[i] for i in top_index],
                "confidence_percent": np.round(probs.max(axis=1) * 100, 2),
            }
        )
