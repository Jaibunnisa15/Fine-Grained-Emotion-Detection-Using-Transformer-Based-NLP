"""
data_processing.py
------------------
Helper functions for cleaning and validating user input.

This module does NOT import torch or transformers, so it is fast to import
and easy to test.
"""

from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Safety limits (they keep the app responsive on an ordinary laptop)
# ---------------------------------------------------------------------------
MAX_CHARS_PER_TEXT = 1000          # longer texts are truncated (with a warning)
MAX_ROWS = 2000                    # maximum number of texts analysed at once
MAX_CSV_BYTES = 5 * 1024 * 1024    # 5 MB upload limit
DEFAULT_TEXT_COLUMN = "text"


class DataValidationError(ValueError):
    """Raised when user input is invalid. The message is safe to show to users."""


# ---------------------------------------------------------------------------
# Single-text helpers
# ---------------------------------------------------------------------------
def clean_text(value: Any) -> str:
    """Convert any value to a clean string: no None/NaN, collapsed whitespace."""
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass
    return re.sub(r"\s+", " ", str(value)).strip()


def truncate_text(text: str, max_chars: int = MAX_CHARS_PER_TEXT) -> Tuple[str, bool]:
    """Cut text to max_chars. Returns (text, was_truncated)."""
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars].rstrip(), True


def validate_single_text(
    raw_text: Any, max_chars: int = MAX_CHARS_PER_TEXT
) -> Tuple[str, bool]:
    """
    Validate one text typed by the user.

    Returns (cleaned_text, was_truncated).
    Raises DataValidationError for empty input or text without any letters.
    """
    text = clean_text(raw_text)
    if not text:
        raise DataValidationError("Please enter some text before clicking Analyze.")
    if not any(ch.isalpha() for ch in text):
        raise DataValidationError(
            "The text must contain at least one letter (numbers or symbols alone "
            "cannot be analysed)."
        )
    return truncate_text(text, max_chars)


# ---------------------------------------------------------------------------
# Multi-text helpers
# ---------------------------------------------------------------------------
def prepare_text_list(
    raw_values: List[Any],
    max_chars: int = MAX_CHARS_PER_TEXT,
    max_rows: int = MAX_ROWS,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean a list of raw texts and drop unusable ones.

    Returns:
        - DataFrame with columns ["row", "text"]; "row" is the 1-based position
          of the text in the original input.
        - stats dict: total_input, valid, skipped, truncated, capped
    Raises DataValidationError if nothing usable remains.
    """
    rows: List[Tuple[int, str]] = []
    skipped = 0
    truncated = 0

    for position, value in enumerate(raw_values, start=1):
        text = clean_text(value)
        if not text or not any(ch.isalpha() for ch in text):
            skipped += 1
            continue
        text, was_cut = truncate_text(text, max_chars)
        truncated += int(was_cut)
        rows.append((position, text))

    if not rows:
        raise DataValidationError(
            "No valid texts were found. Make sure the input is not empty and "
            "contains real sentences."
        )

    capped = max(0, len(rows) - max_rows)
    rows = rows[:max_rows]

    stats = {
        "total_input": len(raw_values),
        "valid": len(rows),
        "skipped": skipped,
        "truncated": truncated,
        "capped": capped,
    }
    return pd.DataFrame(rows, columns=["row", "text"]), stats


def split_lines(raw_text: Any) -> List[str]:
    """Split a text box value into one entry per non-empty line."""
    if raw_text is None:
        return []
    return [line for line in str(raw_text).splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def read_csv_bytes(data: bytes, max_bytes: int = MAX_CSV_BYTES) -> pd.DataFrame:
    """
    Safely read an uploaded CSV file (given as raw bytes) into a DataFrame.
    Raises DataValidationError with a friendly message on any problem.
    """
    if not data:
        raise DataValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise DataValidationError(
            f"The file is too large ({len(data) / 1_048_576:.1f} MB). "
            f"The limit is {max_bytes / 1_048_576:.0f} MB."
        )

    # Excel often saves CSVs as UTF-8 with a BOM, or as Windows-1252 / Latin-1.
    decoded: Optional[str] = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            decoded = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:  # pragma: no cover - latin-1 never fails, kept for safety
        raise DataValidationError("The file could not be decoded as text.")

    try:
        df = pd.read_csv(io.StringIO(decoded))
    except pd.errors.EmptyDataError:
        raise DataValidationError("The CSV file contains no data.")
    except (pd.errors.ParserError, ValueError) as exc:
        raise DataValidationError(f"The file is not a valid CSV file: {exc}")

    if df.empty:
        raise DataValidationError("The CSV file has a header but no data rows.")

    df.columns = [str(col).strip() for col in df.columns]
    return df


def require_column(df: pd.DataFrame, column: str) -> None:
    """Raise DataValidationError if `column` is missing from the DataFrame."""
    if column not in df.columns:
        available = ", ".join(f"'{c}'" for c in df.columns)
        raise DataValidationError(
            f"Column '{column}' was not found in the CSV. "
            f"Available columns: {available}."
        )


def prepare_csv_texts(
    df: pd.DataFrame,
    text_column: str = DEFAULT_TEXT_COLUMN,
    max_chars: int = MAX_CHARS_PER_TEXT,
    max_rows: int = MAX_ROWS,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Validate the text column of a CSV and return cleaned texts + stats."""
    require_column(df, text_column)
    return prepare_text_list(df[text_column].tolist(), max_chars, max_rows)


def prepare_labeled_data(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_chars: int = MAX_CHARS_PER_TEXT,
    max_rows: int = MAX_ROWS,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Prepare a labeled dataset for evaluation.
    Returns a DataFrame with columns ["text", "label"] (labels lower-cased).
    Rows with an empty text or empty label are dropped.
    """
    require_column(df, text_column)
    require_column(df, label_column)
    if text_column == label_column:
        raise DataValidationError("The text column and label column must be different.")

    rows: List[Tuple[str, str]] = []
    skipped = 0
    truncated = 0
    for raw_text, raw_label in zip(df[text_column].tolist(), df[label_column].tolist()):
        text = clean_text(raw_text)
        label = clean_text(raw_label).lower()
        if not text or not label or not any(ch.isalpha() for ch in text):
            skipped += 1
            continue
        text, was_cut = truncate_text(text, max_chars)
        truncated += int(was_cut)
        rows.append((text, label))

    if not rows:
        raise DataValidationError(
            "No valid (text, label) pairs were found in the selected columns."
        )

    capped = max(0, len(rows) - max_rows)
    rows = rows[:max_rows]
    stats = {
        "total_input": len(df),
        "valid": len(rows),
        "skipped": skipped,
        "truncated": truncated,
        "capped": capped,
    }
    return pd.DataFrame(rows, columns=["text", "label"]), stats


# ---------------------------------------------------------------------------
# Export helper
# ---------------------------------------------------------------------------
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralise_formula(value: Any) -> Any:
    """Prefix risky text with an apostrophe so Excel will not run it as a formula."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Convert results to CSV bytes for st.download_button.

    - Text that starts with =, +, -, @ is neutralised ("CSV injection" protection).
    - UTF-8 with BOM is used so Excel on Windows shows special characters correctly.
    """
    safe_df = df.copy()
    for column in safe_df.columns:
        safe_df[column] = safe_df[column].map(_neutralise_formula)
    return safe_df.to_csv(index=False).encode("utf-8-sig")
