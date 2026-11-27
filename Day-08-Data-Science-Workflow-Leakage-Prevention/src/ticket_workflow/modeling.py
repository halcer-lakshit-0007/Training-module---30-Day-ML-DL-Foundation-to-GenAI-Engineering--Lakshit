"""Train-only preprocessing, baseline models, and split metrics."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ticket_workflow.data import FEATURE_COLUMNS, TemporalSplit

MODEL_NAMES = ("most_frequent_baseline", "tfidf_logistic_regression")
SPLIT_NAMES = ("validation", "test")


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only fields available at ticket intake, excluding IDs and outcomes."""
    return frame.loc[:, list(FEATURE_COLUMNS)].copy()


def build_classifier() -> Pipeline:
    """Create preprocessing and classification steps fitted on training rows only."""
    preprocess = ColumnTransformer(
        transformers=[
            ("description", TfidfVectorizer(ngram_range=(1, 2)), "description"),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["channel", "priority"],
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def _score_rows(
    model_name: str,
    split_name: str,
    actual: Iterable[str],
    predicted: Iterable[str],
    row_count: int,
) -> dict[str, object]:
    return {
        "model": model_name,
        "split": split_name,
        "rows": row_count,
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
    }


def evaluate_models(split: TemporalSplit) -> pd.DataFrame:
    """Fit models on training data and evaluate without fitting on later periods."""
    train_x = model_features(split.train)
    train_y = split.train["category"]

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train_x, train_y)

    classifier = build_classifier()
    classifier.fit(train_x, train_y)

    score_rows: list[dict[str, object]] = []
    for split_name in SPLIT_NAMES:
        subset = getattr(split, split_name)
        features = model_features(subset)
        labels = subset["category"]
        score_rows.append(
            _score_rows(
                MODEL_NAMES[0],
                split_name,
                labels,
                baseline.predict(features),
                len(subset),
            )
        )
        score_rows.append(
            _score_rows(
                MODEL_NAMES[1],
                split_name,
                labels,
                classifier.predict(features),
                len(subset),
            )
        )
    return pd.DataFrame(score_rows)
