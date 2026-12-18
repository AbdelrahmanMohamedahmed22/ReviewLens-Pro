"""Streamlit review analysis dashboard. Uses only locally trained trusted artifacts."""
from pathlib import Path
import json
import hashlib

import joblib
import pandas as pd
import sklearn
import streamlit as st

from train import ARTIFACT, predict_review, clean_review
from explainability import explain_prediction
from batch_analysis import (DEMO_REVIEWS, MAX_ROWS, analyze_batch,
                            read_reviews_csv, report_csv, summarize_batch)

st.set_page_config(page_title="ReviewLens | Sentiment analysis", page_icon="🎬", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 2rem;}
[data-testid="stMetric"] {border:1px solid rgba(120,145,160,.25); border-radius:12px; padding:14px;}
.stButton button {border-radius:8px;}
</style>
""", unsafe_allow_html=True)
st.title("ReviewLens Pro")
st.caption("Movie review sentiment analysis • AI Applications · IMDB")
artifact = Path(__file__).resolve().parent / "artifacts" / ARTIFACT

@st.cache_resource
def load_bundle(path: str, modified: int):
    return joblib.load(path)

if not artifact.is_file():
    st.warning("Train the model before opening the application.")
    st.code("python train.py\nstreamlit run app.py", language="bash")
    st.stop()
metadata_path = artifact.parent / "metrics.json"
if metadata_path.is_file():
    version = json.loads(metadata_path.read_text(encoding="utf-8")).get("sklearn_version")
    if version and version != sklearn.__version__:
        st.error(f"Model was trained with scikit-learn {version}. Install that version.")
        st.stop()
try:
    bundle = load_bundle(str(artifact), artifact.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Unable to load local model. Retrain in this environment. ({exc})")
    st.stop()
meta = bundle["metadata"]
if meta["smoke_test"]:
    st.warning("Synthetic smoke-test artifact. These metrics are not IMDB results.")

winner = meta["selected_model"]
model_names = list(bundle["models"])
results = meta["models"]
a, b, c = st.columns(3)
a.metric("Selected model", winner)
b.metric("Held-out test accuracy", f"{results[winner]['accuracy']:.2%}")
c.metric("Reviews after cleaning", f"{meta['data']['clean_rows']:,}")

predict_tab, batch_tab, metrics_tab, method_tab = st.tabs(
    ["Analyze a review", "Review analytics", "Model comparison", "How it works"])
with predict_tab:
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        name = st.selectbox("Classifier", model_names, index=model_names.index(winner))
        examples = {
            "Write my own": "",
            "Positive example": "I loved this movie. The acting was excellent and the story was wonderful.",
            "Negative example": "The movie was boring. The acting was terrible and I hated the ending.",
        }
        chosen = st.radio("Try an example", list(examples), horizontal=True)
        review = st.text_area("Movie review (English)", value=examples[chosen],
                              height=180, max_chars=15000, key=f"review-{chosen}")
        analyze = st.button("Analyze sentiment", type="primary", use_container_width=True)
    with right:
        st.subheader("Prediction")
        if analyze:
            try:
                result = predict_review(bundle, review, name)
                sentiment = result["prediction"]
                if sentiment == "positive":
                    st.success("POSITIVE — Favorable review")
                else:
                    st.error("NEGATIVE — Unfavorable review")
                st.caption(f"Model: {name}")
                if result["votes"]:
                    st.markdown("**Individual model votes**")
                    names = {"lr": "Logistic Regression", "nb": "Naive Bayes", "svm": "Linear SVM"}
                    st.dataframe(pd.DataFrame([
                        {"classifier": names.get(k, k), "vote": v}
                        for k, v in result["votes"].items()
                    ]), hide_index=True)
            except ValueError as exc:
                st.warning(str(exc))
        else:
            st.info("Enter a review and select Analyze sentiment.")
        st.caption("Binary model: positive or negative. Sarcasm, mixed sentiment and unfamiliar domains may be misclassified.")


    if analyze and name == "Tuned Linear SVM":
        try:
            checked = predict_review(bundle, review, name)
        except ValueError:
            checked = None
        if checked is not None:
            explanation = explain_prediction(bundle["models"][name], clean_review(review))
            st.divider()
            st.subheader("Explainable AI — Why this prediction?")
            st.caption("Exact local contributions of TF-IDF features to the linear SVM decision. Positive values favor positive reviews; negative values favor negative reviews.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Decision score", f"{explanation['decision_score']:.4f}")
            m2.metric("Feature sum", f"{explanation['total_contribution']:.4f}")
            m3.metric("Intercept", f"{explanation['intercept']:.4f}")
            rows = explanation["positive_words"] + explanation["negative_words"]
            if rows:
                chart = pd.DataFrame(rows).sort_values("contribution")
                import altair as alt
                st.altair_chart(alt.Chart(chart).mark_bar().encode(
                    x=alt.X("contribution:Q", title="Signed contribution"),
                    y=alt.Y("word:N", sort="-x", title="Word / phrase"),
                    color=alt.Color("sentiment:N", scale=alt.Scale(domain=["negative", "positive"], range=["#dc5353", "#209b65"])),
                    tooltip=["word", "sentiment", alt.Tooltip("contribution:Q", format=".4f")]
                ).properties(height=max(220, 24 * len(chart))), use_container_width=True)
                st.dataframe(chart.rename(columns={"word": "Feature", "contribution": "Contribution", "sentiment": "Direction"}), hide_index=True)
            else:
                st.info("No nonzero feature contributions.")
            st.caption("Feature sum includes all active features, not just the displayed top features. Decision score is not a probability. Contributions reflect learned associations, not causal or linguistic explanations.")
    elif analyze:
        st.info("Exact linear explanations are available for Tuned Linear SVM only. Select that classifier to explain its prediction.")


with batch_tab:
    st.subheader("Review analytics")
    st.caption("Classify a CSV of English movie reviews and find unfavorable feedback. Results are model predictions, not measured accuracy.")
    controls, details = st.columns([1, 1.15], gap="large")
    with controls:
        batch_model = st.selectbox("Batch classifier", model_names,
                                   index=model_names.index(winner), key="batch_model")
        mode = st.radio("Review source", ["Demo reviews", "Upload CSV"],
                        horizontal=True, key="batch_source")
        frame = None
        source_key = ""
        if mode == "Demo reviews":
            frame = pd.DataFrame({"review": DEMO_REVIEWS})
            source_key = "demo"
            st.caption("12 illustrative reviews written for a live demo (not held-out IMDB data). ")
            st.download_button("Download sample CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                               "sample_reviews.csv", "text/csv", key="sample_download")
        else:
            uploaded = st.file_uploader("Choose a UTF-8 CSV", type=["csv"], key="batch_upload",
                                        help=f"Up to {MAX_ROWS:,} reviews and 10 MB per file.")
            if uploaded is not None:
                try:
                    payload = uploaded.getvalue()
                    frame = read_reviews_csv(payload)
                    source_key = hashlib.sha256(payload).hexdigest()
                except ValueError as exc:
                    st.warning(str(exc))
        if frame is not None:
            columns = list(frame.columns)
            preferred = next((i for i, col in enumerate(columns)
                              if str(col).strip().lower() in ("review", "reviews", "text", "comment", "feedback")), 0)
            column = st.selectbox("Column containing reviews", columns, index=preferred, key="batch_column")
            st.write(f"**{len(frame):,} reviews ready**")
            st.dataframe(frame[[column]].head(5), hide_index=True, use_container_width=True)
            signature = (source_key, str(column), batch_model)
            if st.button("Analyze all reviews", type="primary", use_container_width=True, key="batch_run"):
                try:
                    with st.spinner("Analyzing reviews with the saved classifier..."):
                        classified = analyze_batch(bundle, frame[column], batch_model)
                    st.session_state["batch_results"] = (signature, classified)
                except ValueError as exc:
                    st.warning(str(exc))
                    st.session_state.pop("batch_results", None)
        else:
            signature = None
    with details:
        saved_batch = st.session_state.get("batch_results")
        if saved_batch is None or signature is None or saved_batch[0] != signature:
            st.info("Choose the demo or your CSV, then select Analyze all reviews.")
            st.markdown("**What the analytics provides**")
            st.write("Overview of positive and negative predictions, a review table with filters, and CSV export for further inspection.")
        else:
            batch_results = saved_batch[1]
            stats = summarize_batch(batch_results)
            st.markdown("**Sentiment breakdown**")
            m1, m2 = st.columns(2)
            m1.metric("Total reviews", f"{stats['total']:,}")
            m2.metric("Classified", f"{stats['classified']:,}")
            m3, m4 = st.columns(2)
            m3.metric("Positive", f"{stats['positive']:,}")
            m4.metric("Negative", f"{stats['negative']:,}")
            if stats["positive_share"] is not None:
                st.progress(stats["positive_share"], text=f"{stats['positive_share']:.1%} predicted positive among classified reviews")
                breakdown = pd.DataFrame({"Predicted reviews": [stats["positive"], stats["negative"]]},
                                         index=["Positive", "Negative"])
                st.bar_chart(breakdown, color="#007F85")
            else:
                st.warning("No reviews could be classified. Choose more descriptive English reviews.")
            if stats["skipped"]:
                st.warning(f"{stats['skipped']:,} reviews were not analyzed. See their status in the results.")
    if saved_batch is not None and signature is not None and saved_batch[0] == signature:
        st.divider()
        st.subheader("Review results")
        filter_name = st.radio("Filter results", ["All reviews", "Negative", "Positive", "Not analyzed"],
                               horizontal=True, key="batch_filter")
        labels_by_filter = {"Negative": "negative", "Positive": "positive", "Not analyzed": "not analyzed"}
        visible = batch_results if filter_name == "All reviews" else batch_results[
            batch_results["predicted_sentiment"] == labels_by_filter[filter_name]]
        st.caption(f"Showing {len(visible):,} of {len(batch_results):,} rows. Read flagged negative reviews to investigate complaints.")
        st.dataframe(visible, hide_index=True, use_container_width=True,
                     column_config={"review": st.column_config.TextColumn("Review", width="large"),
                                    "predicted_sentiment": "Predicted sentiment", "status": "Status"})
        d1, d2 = st.columns(2)
        d1.download_button("Download all results (CSV)", report_csv(batch_results),
                           "reviewlens_all_results.csv", "text/csv", use_container_width=True, key="batch_all_csv")
        negative_reviews = batch_results[batch_results["predicted_sentiment"] == "negative"]
        d2.download_button("Download negative reviews (CSV)", report_csv(negative_reviews),
                           "reviewlens_negative_reviews.csv", "text/csv", use_container_width=True,
                           disabled=negative_reviews.empty, key="batch_negative_csv")
        st.caption("Review analytics helps prioritize feedback. This model was trained on English movie reviews; results in other domains require separate validation.")

with metrics_tab:
    st.subheader("Measured model performance")
    st.caption("Best model selected using validation accuracy before test evaluation. Ensemble is not guaranteed to outperform every model.")
    table = pd.DataFrame([{"Model": k, "Validation accuracy": v["validation_accuracy"],
                           "Test accuracy": v["accuracy"], "Macro F1": v["macro_f1"]}
                          for k, v in results.items()]).set_index("Model")
    st.bar_chart(table[["Validation accuracy", "Test accuracy"]], stack=False)
    st.dataframe(table.style.format("{:.2%}"), use_container_width=True)
    evaluated = st.selectbox("View confusion matrix for", list(results), index=list(results).index(winner))
    labels = meta["labels"]
    st.dataframe(pd.DataFrame(results[evaluated]["confusion_matrix"],
                             index=[f"Actual {v}" for v in labels],
                             columns=[f"Predicted {v}" for v in labels]), use_container_width=True)
    st.write(f"Macro F1: {results[evaluated]['macro_f1']:.2%}")
    if "oob_accuracy" in results["Random Forest"]:
        st.caption(f"Random Forest OOB accuracy (development set): {results['Random Forest']['oob_accuracy']:.2%}")
    st.download_button("Export comparison CSV", table.to_csv().encode("utf-8"), "model_comparison.csv", "text/csv")

with method_tab:
    st.subheader("Training pipeline")
    st.write("Clean and deduplicate text → stratified split → TF-IDF inside pipelines → tune on training folds → select on validation → refit on development data → evaluate on untouched test.")
    st.write("Hard Voting uses three independent classifier types (Logistic Regression, Naive Bayes, tuned Linear SVM). Each casts one vote; the majority decides.")
    st.json({"Data": meta["data"], "Split counts": meta["split"], "Tuning": meta["tuning"]})

with predict_tab:
    st.divider()
    st.subheader("Aspect-Based Sentiment Analysis")
    st.caption(
        "Explore sentiment toward individual movie aspects "
        "using keyword detection and the trained SVM."
    )

    if analyze and review.strip():
        from aspect_analysis import analyze_aspects

        aspect_results = analyze_aspects(
            bundle["models"]["Tuned Linear SVM"],
            review
        )

        detected = [
            item for item in aspect_results
            if item["sentiment"] != "Not mentioned"
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Detected aspects", len(detected))
        c2.metric("Positive", sum(
            x["sentiment"] == "Positive" for x in detected
        ))
        c3.metric("Negative", sum(
            x["sentiment"] == "Negative" for x in detected
        ))
        c4.metric("Mixed", sum(
            x["sentiment"] == "Mixed" for x in detected
        ))

        for item in aspect_results:
            with st.expander(
                f"{item['aspect']} - {item['sentiment']}"
            ):
                if not item["evidence"]:
                    st.caption("No matching aspect keywords.")
                for evidence in item["evidence"]:
                    if evidence["sentiment"] == "positive":
                        st.success(evidence["text"])
                    else:
                        st.error(evidence["text"])

        st.caption(
            "Experimental hybrid aspect analysis. "
            "Uses keyword matching and clause-level classification. "
            "Not independently validated on an aspect-labeled dataset."
        )
    else:
        st.info("Analyze a movie review to explore its aspects.")


with batch_tab:
    st.divider()
    st.subheader("Smart Insights")
    st.caption(
        "Discover recurring strengths and complaints "
        "across analyzed movie reviews."
    )

    if (
        saved_batch is not None
        and signature is not None
        and saved_batch[0] == signature
    ):
        from smart_insights import (
            generate_insights,
            build_recommendations
        )

        valid_reviews = batch_results[
            batch_results["predicted_sentiment"].isin(
                ["positive", "negative"]
            )
        ]["review"].tolist()

        if st.button(
            "Generate Smart Insights",
            type="primary",
            key="generate_insights"
        ):
            with st.spinner("Discovering review insights..."):
                summary = generate_insights(
                    bundle["models"]["Tuned Linear SVM"],
                    valid_reviews
                )

                st.session_state["smart_insights"] = (
                    signature, summary
                )

        saved_insights = st.session_state.get(
            "smart_insights"
        )

        if (
            saved_insights is not None
            and saved_insights[0] == signature
        ):
            summary = saved_insights[1]

            if summary.empty:
                st.warning("No movie aspects detected.")

            else:
                strengths = summary[summary["Positive"] > 0]
                complaints = summary[summary["Negative"] > 0]

                best = (
                    strengths.sort_values("Positive", ascending=False)
                    .iloc[0]["Aspect"]
                    if not strengths.empty else "None detected"
                )

                worst = (
                    complaints.sort_values("Negative", ascending=False)
                    .iloc[0]["Aspect"]
                    if not complaints.empty else "None detected"
                )

                i1, i2, i3 = st.columns(3)

                i1.metric("Aspects detected", len(summary))
                i2.metric("Top strength", ", ".join(strengths.loc[strengths["Positive"] == strengths["Positive"].max(), "Aspect"]) if not strengths.empty else "None detected")
                i3.metric("Top complaint", ", ".join(complaints.loc[complaints["Negative"] == complaints["Negative"].max(), "Aspect"]) if not complaints.empty else "None detected")

                st.markdown("### Aspect Performance")

                st.bar_chart(
                    summary.set_index("Aspect")[
                        ["Positive", "Negative", "Mixed"]
                    ],
                    color=["#16A34A", "#DC2626", "#F59E0B"],
                    stack=False
                )

                st.dataframe(summary, hide_index=True)

                st.markdown("### Recommendations")

                for recommendation in build_recommendations(summary):
                    st.write("- " + recommendation)

                st.download_button(
                    "Download Insights Report",
                    summary.to_csv(index=False).encode("utf-8-sig"),
                    "reviewlens_insights.csv",
                    "text/csv",
                    key="download_insights"
                )

                st.caption(
                    "Insights use experimental keyword-based aspect "
                    "detection and Tuned Linear SVM predictions. "
                    "Rankings are based on review counts, not measured "
                    "accuracy. Recommendations are rule-based."
                )

    else:
        st.info("Analyze a batch of reviews to unlock Smart Insights.")


from design import apply_design
apply_design(st)


