import unittest
import joblib

from explainability import explain_prediction
from aspect_analysis import analyze_aspects
from smart_insights import generate_insights, build_recommendations


class ProTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        bundle = joblib.load("artifacts/sentiment_models.joblib")
        cls.model = bundle["models"]["Tuned Linear SVM"]

    def test_xai_prediction(self):
        text = "The movie was excellent."
        result = explain_prediction(self.model, text)
        expected = self.model.predict([text])[0]
        self.assertEqual(result["prediction"], expected)

    def test_xai_math(self):
        result = explain_prediction(
            self.model,
            "Excellent acting but terrible story."
        )
        self.assertAlmostEqual(
            result["total_contribution"] + result["intercept"],
            result["decision_score"],
            places=6
        )

    def test_xai_contribution_signs(self):
        result = explain_prediction(
            self.model,
            "Excellent acting but boring story."
        )
        self.assertTrue(all(
            x["contribution"] > 0
            for x in result["positive_words"]
        ))
        self.assertTrue(all(
            x["contribution"] < 0
            for x in result["negative_words"]
        ))

    def test_aspect_detection(self):
        results = analyze_aspects(
            self.model,
            "The acting was excellent but the story was boring."
        )
        aspects = {
            x["aspect"]: x["sentiment"]
            for x in results
        }
        self.assertEqual(aspects["Acting"], "Positive")
        self.assertEqual(aspects["Story"], "Negative")

    def test_missing_aspects(self):
        results = analyze_aspects(self.model, "")
        self.assertTrue(all(
            x["sentiment"] == "Not mentioned"
            for x in results
        ))

    def test_insights(self):
        summary = generate_insights(
            self.model,
            ["The acting was excellent.",
             "The story was terrible."]
        )
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary["Total"].sum(), 2)

    def test_empty_insights(self):
        summary = generate_insights(self.model, [])
        self.assertTrue(summary.empty)

    def test_recommendations(self):
        summary = generate_insights(
            self.model,
            ["The acting was excellent.",
             "The story was terrible."]
        )
        self.assertEqual(
            len(build_recommendations(summary)), 2
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
