"""Batch tests use existing, trusted trained artifacts; no retraining."""
import unittest
from pathlib import Path

import joblib
import pandas as pd

from batch_analysis import (DEMO_REVIEWS, MAX_ROWS, MAX_REVIEW_CHARS,
                            analyze_batch, read_reviews_csv, report_csv, summarize_batch)
from train import ARTIFACT, predict_review


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(Path(__file__).resolve().parent / "artifacts" / ARTIFACT)

    def test_matches_single_inference_for_both_models(self):
        for name in self.bundle["models"]:
            with self.subTest(model=name):
                result = analyze_batch(self.bundle, DEMO_REVIEWS, name)
                expected = [predict_review(self.bundle, text, name)["prediction"] for text in DEMO_REVIEWS]
                self.assertEqual(result["predicted_sentiment"].tolist(), expected)
                self.assertEqual(len(result), len(DEMO_REVIEWS))

    def test_demo_has_both_classes(self):
        result = analyze_batch(self.bundle, DEMO_REVIEWS)
        stats = summarize_batch(result)
        self.assertEqual(stats["classified"], 12)
        self.assertGreater(stats["positive"], 0)
        self.assertGreater(stats["negative"], 0)
        self.assertEqual(stats["positive"] + stats["negative"] + stats["skipped"], stats["total"])

    def test_invalid_rows_are_skipped_in_original_order(self):
        original = [DEMO_REVIEWS[0], "", "!?!!!", "zzzzxxyyy qqqppp", None, "a" * (MAX_REVIEW_CHARS + 1)]
        result = analyze_batch(self.bundle, original)
        self.assertEqual(result["row"].tolist(), list(range(1, 7)))
        self.assertEqual(result["predicted_sentiment"].tolist(), ["positive"] + ["not analyzed"] * 5)
        self.assertEqual(summarize_batch(result)["skipped"], 5)

    def test_all_invalid(self):
        result = analyze_batch(self.bundle, ["", "!!!"])
        stats = summarize_batch(result)
        self.assertEqual(stats["classified"], 0)
        self.assertIsNone(stats["positive_share"])

    def test_csv_read_and_safe_export(self):
        frame = read_reviews_csv(b'review,source\n"Great movie, loved it.",demo\n,blank\n')
        self.assertEqual(frame["review"].tolist(), ["Great movie, loved it.", ""])
        result = analyze_batch(self.bundle, ["=SUM(1,2)", "  @example", "Great movie"])
        exported = report_csv(result).decode("utf-8-sig")
        self.assertIn("'=SUM(1,2)", exported)
        self.assertIn("'  @example", exported)
        self.assertEqual(result.iloc[0]["review"], "=SUM(1,2)")  # export does not modify results

    def test_batch_limits(self):
        for data in (b"", b"review\n", b"\xff\xfe", b"review\n"+b"x\n"*(MAX_ROWS+1)):
            with self.subTest(data=data[:20]), self.assertRaises(ValueError):
                read_reviews_csv(data)
        with self.assertRaises(ValueError):
            analyze_batch(self.bundle, ["x"] * (MAX_ROWS+1))

if __name__ == "__main__":
    unittest.main(verbosity=2)
