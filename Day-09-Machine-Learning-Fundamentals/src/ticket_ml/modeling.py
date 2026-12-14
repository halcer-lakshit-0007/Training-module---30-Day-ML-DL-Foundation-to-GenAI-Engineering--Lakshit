"""Reproducible baseline models and error-analysis evidence."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ticket_ml.data import CANONICAL_LABELS, FEATURE_COLUMNS, TemporalSplit

MODEL_NAMES = ("most_frequent_baseline", "tfidf_logistic_regression")
MISCLASSIFIED_COLUMNS = (
    "model",
    "ticket_id",
    "created_at",
    "actual",
    "predicted",
    "description",
    "channel",
    "priority",
)


@dataclass(frozen=True)
class ExperimentResult:
    metrics: pd.DataFrame
    confusion: pd.DataFrame
    misclassified: pd.DataFrame
    cross_validation: pd.DataFrame = field(default_factory=pd.DataFrame)


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(FEATURE_COLUMNS)].copy()


def build_classifier() -> Pipeline:
    preprocess = ColumnTransformer([
        ("description", TfidfVectorizer(ngram_range=(1, 2)), "description"),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["channel", "priority"]),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )),
    ])


def evaluate_models(split: TemporalSplit) -> ExperimentResult:
    train_x = model_features(split.train)
    train_y = split.train["category"]
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train_x, train_y)
    classifier = build_classifier()
    classifier.fit(train_x, train_y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows: list[dict[str, object]] = []
    for model_name, model in (
        (MODEL_NAMES[0], DummyClassifier(strategy="most_frequent")),
        (MODEL_NAMES[1], build_classifier()),
    ):
        scores = cross_val_score(
            model, train_x, train_y, cv=cv, scoring="f1_macro"
        )
        cv_rows.append({
            "model": model_name,
            "fold_count": int(len(scores)),
            "mean_macro_f1": float(scores.mean()),
            "std_macro_f1": float(scores.std()),
        })

    metric_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    misclassified_rows: list[dict[str, object]] = []

    for model_name, model in (
        (MODEL_NAMES[0], baseline),
        (MODEL_NAMES[1], classifier),
    ):
        for split_name in ("validation", "test"):
            subset = getattr(split, split_name)
            features = model_features(subset)
            actual = subset["category"]
            predicted = pd.Series(model.predict(features), index=subset.index)
            precision, recall, f1, support = precision_recall_fscore_support(
                actual, predicted, labels=CANONICAL_LABELS, zero_division=0
            )
            for label, p, r, f, s in zip(
                CANONICAL_LABELS, precision, recall, f1, support
            ):
                metric_rows.append({
                    "model": model_name,
                    "split": split_name,
                    "class": label,
                    "precision": p,
                    "recall": r,
                    "f1": f,
                    "support": int(s),
                })
            metric_rows.append({
                "model": model_name,
                "split": split_name,
                "class": "__macro__",
                "precision": precision.mean(),
                "recall": recall.mean(),
                "f1": f1_score(actual, predicted, average="macro", zero_division=0),
                "support": int(len(actual)),
            })
            macro_row = metric_rows[-1]
            macro_row["balanced_accuracy"] = balanced_accuracy_score(actual, predicted)
            cm = confusion_matrix(
                actual, predicted, labels=list(CANONICAL_LABELS)
            )
            for row_index, actual_label in enumerate(CANONICAL_LABELS):
                for col_index, predicted_label in enumerate(CANONICAL_LABELS):
                    confusion_rows.append({
                        "model": model_name,
                        "split": split_name,
                        "actual": actual_label,
                        "predicted": predicted_label,
                        "count": int(cm[row_index, col_index]),
                    })

            if split_name == "test":
                wrong = actual.ne(predicted)
                for _, row in subset.loc[wrong].iterrows():
                    misclassified_rows.append({
                        "model": model_name,
                        "ticket_id": row["ticket_id"],
                        "created_at": row["created_at"].date(),
                        "actual": row["category"],
                        "predicted": predicted.loc[row.name],
                        "description": row["description"],
                        "channel": row["channel"],
                        "priority": row["priority"],
                    })

    return ExperimentResult(
        metrics=pd.DataFrame(metric_rows),
        confusion=pd.DataFrame(confusion_rows),
        misclassified=pd.DataFrame(misclassified_rows, columns=MISCLASSIFIED_COLUMNS),
        cross_validation=pd.DataFrame(cv_rows),
    )
