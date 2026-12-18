import numpy as np


def explain_prediction(pipeline, text, top_n=10):
    vectorizer = pipeline.named_steps["tfidf"]
    model = pipeline.named_steps["model"]

    features = vectorizer.get_feature_names_out()
    vector = vectorizer.transform([text]).tocsr()
    weights = model.coef_[0]

    contributions = []

    for idx, value in zip(vector.indices, vector.data):
        score = float(value * weights[idx])

        contributions.append({
            "word": str(features[idx]),
            "contribution": score,
            "sentiment": str(
                model.classes_[1] if score > 0
                else model.classes_[0]
            )
        })

    positive = sorted(
        [x for x in contributions if x["contribution"] > 0],
        key=lambda x: x["contribution"],
        reverse=True
    )[:top_n]

    negative = sorted(
        [x for x in contributions if x["contribution"] < 0],
        key=lambda x: x["contribution"]
    )[:top_n]

    prediction = str(pipeline.predict([text])[0])
    margin = float(model.decision_function(vector)[0])

    return {
        "prediction": prediction,
        "positive_words": positive,
        "negative_words": negative,
        "decision_score": margin,
        "intercept": float(model.intercept_[0]),
        "total_contribution": sum(
            x["contribution"] for x in contributions
        )
    }
