"""Offline smoke tests. Generated samples are not the IMDB dataset."""
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from train import ARTIFACT, VOTING, clean_review, predict_review, prepare_data, split_data, train


class ProjectTests(unittest.TestCase):
    def fixture(self):
        # Deliberately tiny synthetic texts; verifies mechanics only.
        positive = [
            "excellent acting wonderful story",
            "great movie and beautiful ending",
            "amazing performance loved the film",
            "enjoyable story with wonderful acting",
        ]
        negative = [
            "terrible acting boring story",
            "bad movie and awful ending",
            "horrible performance hated the film",
            "dull story with terrible acting",
        ]
        rows = []
        subjects = ["cinema", "drama", "comedy", "scene", "character", "plot", "dialogue", "music"]
        for label, templates in [("positive", positive), ("negative", negative)]:
            for base in templates:
                for subject in subjects:
                    rows.append({"review": f"{base} {subject}", "sentiment": label})
        rows += [{"review": "<b>excellent acting wonderful story cinema</b>", "sentiment": "positive"},
                 {"review": "unlabeled", "sentiment": None},
                 {"review": "<br />", "sentiment": "negative"}]
        return pd.DataFrame(rows)

    def test_clean_preserves_negation(self):
        self.assertEqual(clean_review("<br/> I can't say it isn't GOOD!"), "i can not say it is not good")

    def test_split_and_duplicates(self):
        data, stats = prepare_data(self.fixture())
        self.assertEqual(stats["original_rows"], 67)
        self.assertEqual(stats["clean_rows"], 64)
        split = split_data(data)
        groups = [set(split[k]) for k in ("x_train", "x_val", "x_test")]
        self.assertTrue(all(not a.intersection(b) for i, a in enumerate(groups) for b in groups[i+1:]))
        self.assertEqual(sum(map(len, groups)), len(data))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            meta = train(self.fixture(), "SYNTHETIC SMOKE TEST — NOT IMDB", temp, smoke=True)
            self.assertTrue(meta["smoke_test"])
            self.assertEqual(len(meta["models"]), 8)
            path = Path(temp)
            for filename in (ARTIFACT, "metrics.json", "model_comparison.csv",
                             "model_comparison.png", "confusion_matrix.png"):
                self.assertTrue((path / filename).is_file())
            bundle = joblib.load(path / ARTIFACT)
            for name in bundle["models"]:
                result = predict_review(bundle, "excellent acting wonderful story", name)
                self.assertIn(result["prediction"], ("positive", "negative"))
                if name == VOTING:
                    self.assertEqual(len(result["votes"]), 3)
                    self.assertEqual(result["prediction"], max(("positive", "negative"),
                        key=lambda label: list(result["votes"].values()).count(label)))
            with self.assertRaises(ValueError):
                predict_review(bundle, "!?!")
            with self.assertRaises(ValueError):
                predict_review(bundle, "zzzzxxyyy qqqppp")
            for score in meta["models"].values():
                self.assertEqual(sum(map(sum, score["confusion_matrix"])), meta["split"]["x_test"])
            self.assertEqual(json.loads((path / "metrics.json").read_text())["selected_model"],
                             meta["selected_model"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
