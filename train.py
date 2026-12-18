"""Train an IMDB review classifier; compare individual and ensemble estimators."""
from __future__ import annotations

import argparse
import html
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATASET = "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
LABELS = ["negative", "positive"]
VOTING = "Hard Voting"
ARTIFACT = "sentiment_models.joblib"


# 1. Dataset and preprocessing
def clean_review(text: str) -> str:
    """Clean HTML, URLs, punctuation and spacing, preserving negation."""
    text = html.unescape(text).lower().replace("’", "'")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def load_dataset(csv_path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Read an explicit CSV or download the original IMDB dataset via KaggleHub."""
    if csv_path is not None:
        path = Path(csv_path)
    else:
        local = Path("IMDB Dataset.csv")
        if local.is_file():
            path = local
        else:
            try:
                import kagglehub
                folder = Path(kagglehub.dataset_download(DATASET))
                path = folder / "IMDB Dataset.csv"
            except Exception as exc:
                raise RuntimeError(
                    "Could not download IMDB. Upload IMDB Dataset.csv and pass --csv."
                ) from exc
    df = pd.read_csv(path)
    return df, str(path)


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if not {"review", "sentiment"}.issubset(raw.columns):
        raise ValueError("CSV requires 'review' and 'sentiment' columns.")
    df = raw[["review", "sentiment"]].dropna().copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    if not set(df["sentiment"]).issubset(LABELS):
        raise ValueError("Sentiment must be positive or negative.")
    df["review"] = df["review"].astype(str).map(clean_review)
    df = df[df["review"].ne("")]
    # Remove conflicting normalized duplicates, then keep one row per review.
    conflicts = df.groupby("review")["sentiment"].transform("nunique").gt(1)
    conflict_rows = int(conflicts.sum())
    df = df.loc[~conflicts].drop_duplicates(subset="review").reset_index(drop=True)
    counts = df["sentiment"].value_counts()
    if any(counts.get(label, 0) < 12 for label in LABELS):
        raise ValueError("Need at least 12 distinct cleaned reviews per class.")
    stats = {
        "original_rows": len(raw),
        "clean_rows": len(df),
        "removed_rows": len(raw) - len(df),
        "conflicting_rows": conflict_rows,
        "class_counts": {label: int(counts[label]) for label in LABELS},
    }
    return df, stats


# 2. Split before learning vocabulary or tuning parameters
def split_data(df: pd.DataFrame) -> dict:
    x_dev, x_test, y_dev, y_test = train_test_split(
        df.review, df.sentiment, test_size=0.20, random_state=SEED,
        stratify=df.sentiment,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.20, random_state=SEED, stratify=y_dev,
    )
    return dict(x_dev=x_dev, y_dev=y_dev, x_train=x_train, y_train=y_train,
                x_val=x_val, y_val=y_val, x_test=x_test, y_test=y_test)


# 3. Model construction and training-only hyperparameter searches
def pipeline(estimator):
    # Unigrams + bigrams can represent phrases such as "not good".
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)),
        ("model", estimator),
    ])


def build_candidates(splits: dict, *, smoke: bool = False):
    x, y = splits["x_train"], splits["y_train"]
    svc_grid = GridSearchCV(
        pipeline(LinearSVC(random_state=SEED, max_iter=1500, dual=False)),
        {"model__C": [0.1, 1], "model__loss": ["squared_hinge"]},
        cv=3, scoring="accuracy", n_jobs=1,
    )
    print("Tuning Linear SVM...", flush=True)
    svc_grid.fit(x, y)
    tree_grid = GridSearchCV(
        pipeline(DecisionTreeClassifier(random_state=SEED)),
        {"model__max_depth": [10, 20], "model__criterion": ["gini", "entropy"]},
        cv=3, scoring="accuracy", n_jobs=1,
    )
    print("Tuning Decision Tree...", flush=True)
    tree_grid.fit(x, y)
    lr = LogisticRegression(max_iter=2000, random_state=SEED)
    nb = MultinomialNB()
    tuned_svc = clone(svc_grid.best_estimator_.named_steps["model"])
    # Odd number of models; predictions are labels, not probabilities.
    voting = VotingClassifier(
        estimators=[("lr", clone(lr)), ("nb", clone(nb)), ("svm", clone(tuned_svc))],
        voting="hard", n_jobs=1,
    )
    candidates = {
        "Logistic Regression": pipeline(lr),
        "Multinomial NB": pipeline(nb),
        "Linear SVM": pipeline(LinearSVC(random_state=SEED, max_iter=5000)),
        "Tuned Linear SVM": clone(svc_grid.best_estimator_),
        "Decision Tree": pipeline(DecisionTreeClassifier(
            max_depth=20, random_state=SEED)),
        "Tuned Decision Tree": clone(tree_grid.best_estimator_),
        "Random Forest": pipeline(RandomForestClassifier(
            n_estimators=24 if smoke else 80, max_depth=30,
            max_features="sqrt", random_state=SEED, n_jobs=2, oob_score=True,
            bootstrap=True,
        )),
        VOTING: pipeline(voting),
    }
    tuning = {
        "Linear SVM": {"best_params": svc_grid.best_params_, "cv_accuracy": float(svc_grid.best_score_)},
        "Decision Tree": {"best_params": tree_grid.best_params_, "cv_accuracy": float(tree_grid.best_score_)},
    }
    return candidates, tuning


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "report": classification_report(y_true, y_pred, labels=LABELS,
                                        output_dict=True, zero_division=0),
    }


# 4. Select on validation, then refit on train+validation and evaluate test
def fit_and_compare(candidates: dict, splits: dict):
    validation = {}
    for name, candidate in candidates.items():
        print(f"Validation: {name}", flush=True)
        candidate.fit(splits["x_train"], splits["y_train"])
        validation[name] = evaluate(splits["y_val"], candidate.predict(splits["x_val"]))
    # Selection occurs before any test predictions.
    winner = max(validation, key=lambda n: (
        validation[n]["accuracy"], validation[n]["macro_f1"]))
    print("Selected using validation only:", winner, flush=True)
    fitted, results = {}, {}
    for name, candidate in candidates.items():
        print(f"Final training: {name}", flush=True)
        start = time.perf_counter()
        final = clone(candidate).fit(splits["x_dev"], splits["y_dev"])
        elapsed = time.perf_counter() - start
        score = evaluate(splits["y_test"], final.predict(splits["x_test"]))
        score.update(validation_accuracy=validation[name]["accuracy"],
                     validation_macro_f1=validation[name]["macro_f1"],
                     training_seconds=round(elapsed, 3))
        if name == "Random Forest":
            score["oob_accuracy"] = float(final.named_steps["model"].oob_score_)
        fitted[name], results[name] = final, score
    return winner, fitted, results


def save_results(output: str | Path, *, source: str, stats: dict, tuning: dict,
                 splits: dict, winner: str, fitted: dict, results: dict,
                 smoke: bool = False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": source,
        "smoke_test": smoke,
        "seed": SEED,
        "data": stats,
        "split": {k: len(splits[k]) for k in ("x_train", "x_val", "x_test", "x_dev")},
        "selected_model": winner,
        "selection_rule": "highest validation accuracy, then macro F1; before test evaluation",
        "tuning": tuning,
        "labels": LABELS,
        "sklearn_version": sklearn.__version__,
        "models": results,
    }
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    df = pd.DataFrame([
        {"model": name, "validation_accuracy": result["validation_accuracy"],
         "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"],
         "training_seconds": result["training_seconds"]}
        for name, result in results.items()
    ]).sort_values("validation_accuracy", ascending=False)
    df.to_csv(output / "model_comparison.csv", index=False)
    # Keep only the validation-selected model and the ensemble for the app.
    models = {name: fitted[name] for name in dict.fromkeys([winner, VOTING])}
    joblib.dump({"metadata": metadata, "models": models}, output / ARTIFACT, compress=3)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = df.iloc[::-1]
    ax.barh(plot_df.model, plot_df.test_accuracy * 100, color=[
        "#0d9488" if name == winner else "#537da3" for name in plot_df.model
    ])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Held-out test accuracy (%)")
    ax.set_title("Model comparison" + (" (SMOKE TEST ONLY)" if smoke else ""))
    for i, v in enumerate(plot_df.test_accuracy * 100):
        ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=150)
    plt.close(fig)

    cm = results[winner]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(winner + (" (smoke test)" if smoke else ""))
    threshold = max(max(row) for row in cm) / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > threshold else "black", fontsize=16)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    report_lines = [
        "# AI-Powered Sentiment Analysis Using Ensemble Learning",
        "",
        "AI Applications — Faculty of Engineering",
        "",
        "**SYNTHETIC SMOKE TEST ONLY — NOT IMDB RESULTS**" if smoke else
        "Dataset: " + source,
        "",
        "## Objective",
        "Classify English movie reviews as positive or negative with supervised machine learning.",
        "",
        "## Data and experimental design",
        f"Original rows: {stats['original_rows']}; cleaned unique reviews: {stats['clean_rows']}.",
        f"Removed rows: {stats['removed_rows']}; conflicting normalized rows: {stats['conflicting_rows']}.",
        f"Class counts: {stats['class_counts']}.",
        f"Training for selection: {len(splits['x_train'])}; validation: {len(splits['x_val'])}; "
        f"held-out test: {len(splits['x_test'])}.",
        "Text cleaning preserves negation; TF-IDF uses up to 5,000 features and unigrams/bigrams. "
        "GridSearchCV places TF-IDF within each fold. Model selection uses validation only. "
        "Final models are refit on training plus validation before testing.",
        "",
        "## Results",
        "| Model | Validation accuracy | Test accuracy | Test macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, score in results.items():
        report_lines.append(
            f"| {name} | {score['validation_accuracy']:.2%} | "
            f"{score['accuracy']:.2%} | {score['macro_f1']:.2%} |"
        )
    report_lines += [
        "",
        f"Validation-selected model: **{winner}**. Its held-out test accuracy: "
        f"**{results[winner]['accuracy']:.2%}**.",
        f"Hard Voting held-out test accuracy: **{results[VOTING]['accuracy']:.2%}**.",
        "Hard Voting does not guarantee higher accuracy than an individual model.",
        "",
        "![Model comparison](model_comparison.png)",
        "",
        "![Selected model confusion matrix](confusion_matrix.png)",
        "",
        "## Hyperparameter search",
        f"- Linear SVM: {tuning['Linear SVM']['best_params']}",
        f"- Decision Tree: {tuning['Decision Tree']['best_params']}",
        f"- Random Forest OOB accuracy: {results['Random Forest']['oob_accuracy']:.2%}",
        "",
        "## Application",
        "The Streamlit application loads the validation-selected model and hard voting ensemble. "
        "It predicts English review sentiment and displays the measured comparison and confusion matrices.",
        "",
        "## Limitations",
        "The classifier is binary, not a neutral or mixed-sentiment detector. "
        "Sarcasm, word order, domain shifts and unfamiliar vocabulary can cause errors. "
        "Results are specific to this dataset and split.",
        "",
        "## Course connection",
        "Lecture 2: SVM and regularization parameter C; Lectures 4–5: Decision Trees, "
        "Gini impurity, entropy and tree complexity; Lecture 7: Hard Voting, Bagging and OOB evaluation.",
    ]
    (output / "AI_Applications_Report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(df.to_string(index=False), flush=True)
    return metadata


def predict_review(bundle: dict, review: str, model_name: str | None = None) -> dict:
    cleaned = clean_review(review)
    if not cleaned:
        raise ValueError("Enter an English movie review containing words.")
    name = model_name or bundle["metadata"]["selected_model"]
    model = bundle["models"][name]
    vectorizer = model.named_steps["tfidf"]
    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        raise ValueError("No known words in this review; try a more descriptive English review.")
    prediction = str(model.predict([cleaned])[0])
    votes = {}
    if name == VOTING:
        estimator = model.named_steps["model"]
        for (short_name, _), fitted in zip(estimator.estimators, estimator.estimators_):
            encoded = fitted.predict(features)[0]
            votes[short_name] = str(estimator.le_.inverse_transform([encoded])[0])
    return {"prediction": prediction, "model": name, "votes": votes}


def train(raw, source, output, *, smoke=False):
    prepared, stats = prepare_data(raw)
    splits = split_data(prepared)
    candidates, tuning = build_candidates(splits, smoke=smoke)
    winner, fitted, results = fit_and_compare(candidates, splits)
    return save_results(output, source=source, stats=stats, tuning=tuning,
                        splits=splits, winner=winner, fitted=fitted,
                        results=results, smoke=smoke)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Local IMDB Dataset.csv; otherwise download via KaggleHub.")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    raw, source = load_dataset(args.csv)
    train(raw, source, args.out)


if __name__ == "__main__":
    main()
