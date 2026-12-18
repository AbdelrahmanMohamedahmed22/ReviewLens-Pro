"""Batch inference with the already trained ReviewLens pipeline."""
from __future__ import annotations

import io
from typing import Iterable

import numpy as np
import pandas as pd

from train import clean_review

MAX_ROWS = 5000
MAX_BYTES = 10 * 1024 * 1024
MAX_REVIEW_CHARS = 15000
DEMO_REVIEWS = [
    "I loved this movie. The acting was excellent and the story was wonderful.",
    "The movie was boring. The acting was terrible and I hated the ending.",
    "A fantastic film with brilliant performances and a beautiful story.",
    "A complete waste of time. The plot was awful and the characters were annoying.",
    "Wonderful acting and a really enjoyable movie. I highly recommend it.",
    "This was a dreadful film with a boring plot and terrible acting.",
    "The cast was great and the film was entertaining from start to finish.",
    "I enjoyed every minute. The story was touching and the performances were superb.",
    "I did not enjoy this movie. It was not good.",
    "An excellent movie with a wonderful ending. I would watch it again.",
    "The movie was disappointing, poorly written and far too long.",
    "This is a beautiful and memorable film with amazing acting.",
]


def read_reviews_csv(data: bytes) -> pd.DataFrame:
    """Read UTF-8 CSV without treating text such as 'NA' as missing."""
    if not data:
        raise ValueError("The CSV file is empty.")
    if len(data) > MAX_BYTES:
        raise ValueError("The CSV file must be at most 10 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig",
                            dtype=str, keep_default_na=False, nrows=MAX_ROWS + 1)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError("Use a valid UTF-8 CSV with a header and review text.") from exc
    if frame.empty:
        raise ValueError("The CSV needs at least one review row.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Analyze at most {MAX_ROWS:,} reviews per batch.")
    return frame


def analyze_batch(bundle: dict, reviews: Iterable, model_name: str | None = None) -> pd.DataFrame:
    """Use the trained TF-IDF and classifier. Skip invalid or unknown reviews.

    Input order and raw review text are preserved. A skipped row is never
    silently classified. Positives and negatives are predictions, not labels.
    """
    name = model_name or bundle["metadata"]["selected_model"]
    if name not in bundle["models"]:
        raise ValueError("Select a saved classifier.")
    raw = ["" if value is None or pd.isna(value) else str(value) for value in reviews]
    if not raw:
        raise ValueError("No reviews to analyze.")
    if len(raw) > MAX_ROWS:
        raise ValueError(f"Analyze at most {MAX_ROWS:,} reviews per batch.")

    result = pd.DataFrame({"row": range(1, len(raw) + 1), "review": raw,
                           "predicted_sentiment": ["not analyzed"] * len(raw),
                           "status": [""] * len(raw)})
    positions, cleaned = [], []
    for i, review in enumerate(raw):
        if len(review) > MAX_REVIEW_CHARS:
            result.at[i, "status"] = "Review exceeds 15,000 characters"
            continue
        text = clean_review(review)
        if not text:
            result.at[i, "status"] = "Empty or no English words"
            continue
        positions.append(i)
        cleaned.append(text)

    if positions:
        model = bundle["models"][name]
        vectorizer = model.named_steps["tfidf"]
        features = vectorizer.transform(cleaned)
        known = np.asarray(features.getnnz(axis=1)).ravel() > 0
        for idx, recognized in zip(positions, known):
            if not recognized:
                result.at[idx, "status"] = "No known vocabulary"
        if known.any():
            labels = model.named_steps["model"].predict(features[known])
            for pos, label in zip(np.asarray(positions)[known], labels):
                label = str(label)
                if label not in {"positive", "negative"}:
                    raise ValueError("Saved model returned an unexpected label.")
                result.at[int(pos), "predicted_sentiment"] = label
                result.at[int(pos), "status"] = "Classified"
    return result


def summarize_batch(result: pd.DataFrame) -> dict:
    counts = result["predicted_sentiment"].value_counts()
    positive = int(counts.get("positive", 0))
    negative = int(counts.get("negative", 0))
    classified = positive + negative
    return {"total": len(result), "positive": positive, "negative": negative,
            "classified": classified, "skipped": len(result) - classified,
            "positive_share": positive / classified if classified else None}


def report_csv(result: pd.DataFrame) -> bytes:
    """Prevent formula interpretation when untrusted reviews open in Excel."""
    exported = result.copy()
    prefix = ("=", "+", "-", "@", "\t", "\r", "\n")
    exported["review"] = exported["review"].map(
        lambda value: "'" + value if value.lstrip().startswith(prefix)
        or value.startswith(("\t", "\r", "\n")) else value)
    return exported.to_csv(index=False).encode("utf-8-sig")
