import pandas as pd
from aspect_analysis import analyze_aspects


def generate_insights(pipeline, reviews):
    records = []

    for review in reviews:
        if not isinstance(review, str) or not review.strip():
            continue

        for item in analyze_aspects(pipeline, review):
            if item["sentiment"] != "Not mentioned":
                records.append({
                    "aspect": item["aspect"],
                    "sentiment": item["sentiment"]
                })

    if not records:
        return pd.DataFrame(columns=[
            "Aspect", "Positive", "Negative",
            "Mixed", "Total", "Negative %"
        ])

    frame = pd.DataFrame(records)

    summary = pd.crosstab(
        frame["aspect"],
        frame["sentiment"]
    ).reindex(
        columns=["Positive", "Negative", "Mixed"],
        fill_value=0
    )

    summary["Total"] = summary.sum(axis=1)

    summary["Negative %"] = (
        summary["Negative"] / summary["Total"] * 100
    ).round(2)

    summary.index.name = "Aspect"

    return summary.reset_index().sort_values(
        ["Negative", "Total"],
        ascending=False
    )


def build_recommendations(summary):
    recommendations = []

    for _, row in summary.iterrows():
        aspect = row["Aspect"]

        if row["Negative"] > row["Positive"]:
            recommendations.append(
                f"Investigate complaints related to {aspect.lower()}."
            )

        elif row["Positive"] > row["Negative"]:
            recommendations.append(
                f"Maintain strengths related to {aspect.lower()}."
            )

        else:
            recommendations.append(
                f"Review mixed feedback about {aspect.lower()}."
            )

    return recommendations
