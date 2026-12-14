"""Controlled model variants, validation selection, and one final test evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ticket_tuning.data import CANONICAL_LABELS, FEATURE_COLUMNS, TemporalSplit


@dataclass(frozen=True)
class Candidate:
    name: str
    class_weight: str | None
    c_value: float
    ngram_range: tuple[int, int]
    changed_factor: str
    rationale: str


CANDIDATES = (
    Candidate(
        "day09_reference_balanced_c1_bigram",
        "balanced",
        1.0,
        (1, 2),
        "reference",
        "Day 09 pipeline: balanced classes, C=1, unigrams and bigrams.",
    ),
    Candidate(
        "unweighted_classes",
        None,
        1.0,
        (1, 2),
        "class_weight only",
        "Check whether class weighting helps when class counts are similar.",
    ),
    Candidate(
        "stronger_regularization_c0_1",
        "balanced",
        0.1,
        (1, 2),
        "regularization C only",
        "Lower C applies stronger regularization to test possible overfitting.",
    ),
    Candidate(
        "weaker_regularization_c10",
        "balanced",
        10.0,
        (1, 2),
        "regularization C only",
        "Higher C applies weaker regularization to test possible underfitting.",
    ),
    Candidate(
        "unigrams_only",
        "balanced",
        1.0,
        (1, 1),
        "text n-gram range only",
        "Remove bigrams to test whether simpler text features generalize better.",
    ),
)
BASELINE = CANDIDATES[0]


@dataclass(frozen=True)
class ExperimentResult:
    experiment_table: pd.DataFrame
    validation_per_class: pd.DataFrame
    selected_candidate: Candidate
    final_test_metrics: pd.DataFrame
    final_test_confusion: pd.DataFrame
    final_test_misclassified: pd.DataFrame


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(FEATURE_COLUMNS)].copy()


def build_model(candidate: Candidate) -> Pipeline:
    preprocess = ColumnTransformer([
        ("description", TfidfVectorizer(ngram_range=candidate.ngram_range), "description"),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["channel", "priority"]),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(
            class_weight=candidate.class_weight,
            C=candidate.c_value,
            max_iter=1000,
            random_state=42,
        )),
    ])


def _per_class_metrics(
    candidate_name: str,
    actual: pd.Series,
    predicted: pd.Series,
    split_name: str,
) -> list[dict[str, object]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=CANONICAL_LABELS,
        zero_division=0,
    )
    return [
        {
            "model": candidate_name,
            "split": split_name,
            "class": label,
            "precision": float(p),
            "recall": float(r),
            "f1": float(score),
            "support": int(count),
        }
        for label, p, r, score, count in zip(
            CANONICAL_LABELS, precision, recall, f1, support
        )
    ]


def run_experiments(split: TemporalSplit) -> ExperimentResult:
    train_x = model_features(split.train)
    train_y = split.train["category"]
    validation_x = model_features(split.validation)
    validation_y = split.validation["category"]
    table_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    validation_scores: dict[str, float] = {}

    for candidate in CANDIDATES:
        model = build_model(candidate)
        model.fit(train_x, train_y)
        train_predictions = pd.Series(model.predict(train_x), index=split.train.index)
        validation_predictions = pd.Series(
            model.predict(validation_x), index=split.validation.index
        )
        train_f1 = f1_score(train_y, train_predictions, average="macro", zero_division=0)
        validation_f1 = f1_score(
            validation_y, validation_predictions, average="macro", zero_division=0
        )
        validation_scores[candidate.name] = float(validation_f1)
        table_rows.append({
            "model": candidate.name,
            "changed_factor": candidate.changed_factor,
            "class_weight": candidate.class_weight or "none",
            "C": candidate.c_value,
            "ngram_range": f"{candidate.ngram_range[0]}-{candidate.ngram_range[1]}",
            "train_macro_f1": float(train_f1),
            "validation_macro_f1": float(validation_f1),
            "validation_balanced_accuracy": float(
                balanced_accuracy_score(validation_y, validation_predictions)
            ),
            "train_validation_gap": float(train_f1 - validation_f1),
            "rationale": candidate.rationale,
        })
        class_rows.extend(
            _per_class_metrics(
                candidate.name, validation_y, validation_predictions, "validation"
            )
        )

    # Deterministic tie-break: keep the original Day 09 configuration when tied.
    selected = max(
        CANDIDATES,
        key=lambda candidate: (
            validation_scores[candidate.name],
            candidate.name == BASELINE.name,
        ),
    )

    final_train = pd.concat([split.train, split.validation], axis=0)
    final_model = build_model(selected)
    final_model.fit(model_features(final_train), final_train["category"])

    # The test set is touched only for this single final selected model.
    test_x = model_features(split.test)
    test_y = split.test["category"]
    test_predictions = pd.Series(final_model.predict(test_x), index=split.test.index)
    final_metrics = pd.DataFrame(
        _per_class_metrics(selected.name, test_y, test_predictions, "test")
    )
    final_metrics = pd.concat([
        final_metrics,
        pd.DataFrame([{
            "model": selected.name,
            "split": "test",
            "class": "__macro__",
            "precision": float(final_metrics["precision"].mean()),
            "recall": float(final_metrics["recall"].mean()),
            "f1": float(f1_score(test_y, test_predictions, average="macro", zero_division=0)),
            "support": int(len(test_y)),
            "balanced_accuracy": float(balanced_accuracy_score(test_y, test_predictions)),
            "accuracy": float(accuracy_score(test_y, test_predictions)),
        }]),
    ], ignore_index=True)

    matrix = confusion_matrix(test_y, test_predictions, labels=list(CANONICAL_LABELS))
    confusion_rows = [
        {
            "actual": actual_label,
            "predicted": predicted_label,
            "count": int(matrix[row_index, col_index]),
        }
        for row_index, actual_label in enumerate(CANONICAL_LABELS)
        for col_index, predicted_label in enumerate(CANONICAL_LABELS)
    ]
    errors = split.test.loc[test_y.ne(test_predictions)].copy()
    misclassified = pd.DataFrame({
        "ticket_id": errors["ticket_id"].to_numpy(),
        "created_at": errors["created_at"].dt.strftime("%Y-%m-%d").to_numpy(),
        "actual": errors["category"].to_numpy(),
        "predicted": test_predictions.loc[errors.index].to_numpy(),
        "description": errors["description"].to_numpy(),
        "channel": errors["channel"].to_numpy(),
        "priority": errors["priority"].to_numpy(),
    }, columns=[
        "ticket_id", "created_at", "actual", "predicted",
        "description", "channel", "priority",
    ])
    return ExperimentResult(
        experiment_table=pd.DataFrame(table_rows),
        validation_per_class=pd.DataFrame(class_rows),
        selected_candidate=selected,
        final_test_metrics=final_metrics,
        final_test_confusion=pd.DataFrame(confusion_rows),
        final_test_misclassified=misclassified,
    )
