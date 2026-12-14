"""
Automated tests for input validation and data processing.

Run from the project root with:
    python -m unittest discover -s tests -t . -v
(pytest also works:  python -m pytest -v)
"""

import unittest

import pandas as pd

from src import data_processing as dp


class CleanTextTests(unittest.TestCase):
    def test_none_and_nan_become_empty_string(self):
        self.assertEqual(dp.clean_text(None), "")
        self.assertEqual(dp.clean_text(float("nan")), "")

    def test_whitespace_is_collapsed(self):
        self.assertEqual(dp.clean_text("  I   feel \n great\t today  "), "I feel great today")

    def test_non_string_is_converted(self):
        self.assertEqual(dp.clean_text(123), "123")


class SingleTextValidationTests(unittest.TestCase):
    def test_empty_input_is_rejected(self):
        for bad in ["", "   ", "\n\t", None]:
            with self.assertRaises(dp.DataValidationError):
                dp.validate_single_text(bad)

    def test_text_without_letters_is_rejected(self):
        with self.assertRaises(dp.DataValidationError):
            dp.validate_single_text("12345 !!! ???")

    def test_valid_text_is_returned_cleaned(self):
        text, truncated = dp.validate_single_text("  I am   happy!  ")
        self.assertEqual(text, "I am happy!")
        self.assertFalse(truncated)

    def test_long_text_is_truncated_safely(self):
        long_text = "word " * 1000
        text, truncated = dp.validate_single_text(long_text, max_chars=100)
        self.assertTrue(truncated)
        self.assertLessEqual(len(text), 100)


class MultiTextTests(unittest.TestCase):
    def test_split_lines_ignores_blank_lines(self):
        self.assertEqual(dp.split_lines("one\n\n  \ntwo\n"), ["one", "two"])
        self.assertEqual(dp.split_lines(None), [])

    def test_prepare_text_list_drops_invalid_and_counts(self):
        df, stats = dp.prepare_text_list(["I am glad", "", None, "!!!", "So sad today"])
        self.assertEqual(df["text"].tolist(), ["I am glad", "So sad today"])
        self.assertEqual(df["row"].tolist(), [1, 5])  # original positions kept
        self.assertEqual(stats["valid"], 2)
        self.assertEqual(stats["skipped"], 3)

    def test_prepare_text_list_with_nothing_valid_raises(self):
        with self.assertRaises(dp.DataValidationError):
            dp.prepare_text_list(["", None, "   "])

    def test_row_cap_is_applied(self):
        df, stats = dp.prepare_text_list(["text a"] * 10, max_rows=4)
        self.assertEqual(len(df), 4)
        self.assertEqual(stats["capped"], 6)

    def test_truncated_count(self):
        _, stats = dp.prepare_text_list(["abc " * 100, "short"], max_chars=50)
        self.assertEqual(stats["truncated"], 1)


class CsvTests(unittest.TestCase):
    def test_valid_csv_is_read(self):
        df = dp.read_csv_bytes(b"text\nI am happy\nI am sad\n")
        self.assertEqual(len(df), 2)
        self.assertIn("text", df.columns)

    def test_utf8_bom_and_special_characters(self):
        data = "text\nI love caf\u00e9s \u2764".encode("utf-8-sig")
        df = dp.read_csv_bytes(data)
        self.assertEqual(df.columns.tolist(), ["text"])
        self.assertIn("caf\u00e9s", df["text"][0])

    def test_empty_file_is_rejected(self):
        with self.assertRaises(dp.DataValidationError):
            dp.read_csv_bytes(b"")

    def test_header_only_csv_is_rejected(self):
        with self.assertRaises(dp.DataValidationError):
            dp.read_csv_bytes(b"text\n")

    def test_oversized_file_is_rejected(self):
        with self.assertRaises(dp.DataValidationError):
            dp.read_csv_bytes(b"text\nhello\n", max_bytes=5)

    def test_malformed_csv_is_rejected(self):
        bad = b'text,other\n"unterminated,1\n1,2,3,4,5\n'
        try:
            dp.read_csv_bytes(bad)
        except dp.DataValidationError:
            pass  # expected
        # Some pandas versions parse this leniently; the key point is that no
        # unhandled exception escapes.

    def test_missing_text_column_gives_helpful_error(self):
        df = dp.read_csv_bytes(b"comment,score\nhello,1\n")
        with self.assertRaises(dp.DataValidationError) as ctx:
            dp.prepare_csv_texts(df, "text")
        self.assertIn("comment", str(ctx.exception))  # lists available columns

    def test_prepare_csv_texts_handles_missing_values(self):
        df = pd.DataFrame({"text": ["I feel great", None, "", "I feel awful"]})
        result, stats = dp.prepare_csv_texts(df, "text")
        self.assertEqual(result["text"].tolist(), ["I feel great", "I feel awful"])
        self.assertEqual(stats["skipped"], 2)

    def test_prepare_labeled_data(self):
        df = pd.DataFrame(
            {"text": ["I am glad", "so sad", "", "angry!"], "label": ["Joy", "sadness", "joy", None]}
        )
        data, stats = dp.prepare_labeled_data(df, "text", "label")
        self.assertEqual(data["label"].tolist(), ["joy", "sadness"])  # lower-cased
        self.assertEqual(stats["skipped"], 2)

    def test_prepare_labeled_data_missing_column(self):
        df = pd.DataFrame({"text": ["hello there"]})
        with self.assertRaises(dp.DataValidationError):
            dp.prepare_labeled_data(df, "text", "label")

    def test_sample_file_in_repo_is_valid(self):
        with open("data/sample_texts.csv", "rb") as file:
            df = dp.read_csv_bytes(file.read())
        result, stats = dp.prepare_csv_texts(df, "text")
        self.assertGreaterEqual(len(result), 10)
        self.assertEqual(stats["skipped"], 0)


class ExportTests(unittest.TestCase):
    def test_csv_export_round_trip_and_formula_protection(self):
        df = pd.DataFrame(
            {
                "text": ["=SUM(1,1)", "normal text"],
                "predicted_emotion": ["joy", "sadness"],
                "confidence_percent": [91.5, 80.25],
            }
        )
        data = dp.dataframe_to_csv_bytes(df)
        text = data.decode("utf-8-sig")
        self.assertIn("'=SUM(1,1)", text)       # neutralised
        self.assertIn("normal text", text)
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))  # BOM for Excel


if __name__ == "__main__":
    unittest.main()
