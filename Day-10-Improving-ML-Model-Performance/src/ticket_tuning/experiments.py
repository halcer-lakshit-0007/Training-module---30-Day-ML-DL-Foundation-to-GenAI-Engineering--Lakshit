"""Controlled model variants, validation selection, and one final test evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    top_k_accuracy_score,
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
CLASS_METRIC_COLUMNS = (
    "model",
    "split",
    "metric_scope",
    "class",
    "precision",
    "recall",
    "f1",
    "support",
    "specificity",
    "false_positive_rate",
    "false_negative_rate",
    "roc_auc_ovr",
    "accuracy",
    "balanced_accuracy",
    "log_loss",
    "multiclass_brier_score",
    "top_2_accuracy",
    "macro_roc_auc_ovr",
    "matthews_corrcoef",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "micro_precision",
    "micro_recall",
    "micro_f1",
)
ERROR_COLUMNS = (
    "model",
    "ticket_id",
    "created_at",
    "actual",
    "predicted",
    "predicted_probability",
    "runner_up",
    "runner_up_probability",
    "description",
    "channel",
    "priority",
)


@dataclass(frozen=True)
class ExperimentResult:
    experiment_table: pd.DataFrame
    training_per_class: pd.DataFrame
    validation_per_class: pd.DataFrame
    validation_confusion: pd.DataFrame
    validation_misclassified: pd.DataFrame
    selected_candidate: Candidate
    final_test_metrics: pd.DataFrame
    final_test_confusion: pd.DataFrame
    final_test_misclassified: pd.DataFrame


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    text = features["description"].fillna("").astype(str).str.strip()
    has_token = text.str.contains(r"(?u)\b\w\w+\b", regex=True)
    if not has_token.any():
        text = pd.Series(
            "missingdescriptiontoken",
            index=features.index,
            dtype="string",
        )
    features["description"] = text
    return features


def build_model(candidate: Candidate) -> Pipeline:
    preprocess = ColumnTransformer([
        (
            "description",
            TfidfVectorizer(ngram_range=candidate.ngram_range),
            "description",
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["channel", "priority"],
        ),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        (
            "classifier",
            LogisticRegression(
                class_weight=candidate.class_weight,
                C=candidate.c_value,
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])


def _probabilities_and_predictions(
    model: Pipeline, features: pd.DataFrame
) -> tuple[np.ndarray, pd.Series]:
    classifier_classes = model.named_steps["classifier"].classes_
    raw_probabilities = model.predict_proba(features)
    probabilities = (
        pd.DataFrame(raw_probabilities, columns=classifier_classes)
        .reindex(columns=CANONICAL_LABELS, fill_value=0.0)
        .to_numpy(dtype=float)
    )
    labels = np.asarray(CANONICAL_LABELS, dtype=object)[probabilities.argmax(axis=1)]
    return probabilities, pd.Series(labels, index=features.index, name="predicted")


def _evaluation_metrics(
    model_name: str,
    split_name: str,
    actual: pd.Series,
    probabilities: np.ndarray,
    predicted: pd.Series,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    labels = list(CANONICAL_LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=labels)
    class_metrics: list[dict[str, Any]] = []
    actual_values = actual.to_numpy()

    for index, label in enumerate(labels):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        true_negative = int(matrix.sum() - true_positive - false_positive - false_negative)
        negatives = true_negative + false_positive
        specificity = true_negative / negatives if negatives else float("nan")
        class_present = np.count_nonzero(actual_values == label)
        class_absent = len(actual_values) - class_present
        auc = (
            float(roc_auc_score(actual_values == label, probabilities[:, index]))
            if class_present and class_absent
            else float("nan")
        )
        class_metrics.append({
            "model": model_name,
            "split": split_name,
            "metric_scope": "class",
            "class": label,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "specificity": specificity,
            "false_positive_rate": 1.0 - specificity if negatives else float("nan"),
            "false_negative_rate": (
                false_negative / (true_positive + false_negative)
                if true_positive + false_negative
                else float("nan")
            ),
            "roc_auc_ovr": auc,
        })

    macro = precision_recall_fscore_support(
        actual, predicted, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        actual, predicted, labels=labels, average="weighted", zero_division=0
    )
    micro = precision_recall_fscore_support(
        actual, predicted, labels=labels, average="micro", zero_division=0
    )
    all_classes_present = set(actual_values) == set(labels)
    metric_values = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "micro_precision": float(micro[0]),
        "micro_recall": float(micro[1]),
        "micro_f1": float(micro[2]),
        "log_loss": float(log_loss(actual, probabilities, labels=labels)),
        "multiclass_brier_score": float(
            np.mean(
                np.sum(
                    (probabilities - pd.get_dummies(actual).reindex(
                        columns=labels, fill_value=0
                    ).to_numpy()) ** 2,
                    axis=1,
                )
            )
        ),
        "top_2_accuracy": float(
            top_k_accuracy_score(
                actual,
                probabilities,
                k=2,
                labels=labels,
            )
        ),
        "macro_roc_auc_ovr": (
            float(roc_auc_score(
                actual,
                probabilities,
                labels=labels,
                multi_class="ovr",
                average="macro",
            ))
            if all_classes_present
            else float("nan")
        ),
        "matthews_corrcoef": float(matthews_corrcoef(actual, predicted)),
        "support": int(len(actual)),
    }
    aggregate_metrics: list[dict[str, Any]] = []
    for scope, scores in (
        ("macro", macro),
        ("weighted", weighted),
        ("micro", micro),
    ):
        aggregate_metrics.append({
            "model": model_name,
            "split": split_name,
            "metric_scope": scope,
            "class": f"__{scope}__",
            "precision": float(scores[0]),
            "recall": float(scores[1]),
            "f1": float(scores[2]),
            "support": int(len(actual)),
            "specificity": float("nan"),
            "false_positive_rate": float("nan"),
            "false_negative_rate": float("nan"),
            "roc_auc_ovr": float("nan"),
        })
    aggregate_metrics.append({
        "model": model_name,
        "split": split_name,
        "metric_scope": "overall",
        "class": "__overall__",
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        **metric_values,
        "specificity": float("nan"),
        "false_positive_rate": float("nan"),
        "false_negative_rate": float("nan"),
        "roc_auc_ovr": metric_values["macro_roc_auc_ovr"],
        **metric_values,
    })
    return class_metrics + aggregate_metrics, metric_values


def _confusion_rows(
    model_name: str,
    split_name: str,
    actual: pd.Series,
    predicted: pd.Series,
) -> list[dict[str, Any]]:
    matrix = confusion_matrix(actual, predicted, labels=list(CANONICAL_LABELS))
    return [
        {
            "model": model_name,
            "split": split_name,
            "actual": actual_label,
            "predicted": predicted_label,
            "count": int(matrix[row_index, col_index]),
        }
        for row_index, actual_label in enumerate(CANONICAL_LABELS)
        for col_index, predicted_label in enumerate(CANONICAL_LABELS)
    ]


def _misclassified_rows(
    model_name: str,
    frame: pd.DataFrame,
    actual: pd.Series,
    probabilities: np.ndarray,
    predicted: pd.Series,
) -> pd.DataFrame:
    wrong_indices = actual.index[actual.ne(predicted)]
    rows: list[dict[str, Any]] = []
    for index in wrong_indices:
        probability_row = probabilities[frame.index.get_loc(index)]
        ranked = np.argsort(probability_row)[::-1]
        row = frame.loc[index]
        rows.append({
            "model": model_name,
            "ticket_id": row["ticket_id"],
            "created_at": row["created_at"].strftime("%Y-%m-%d"),
            "actual": actual.loc[index],
            "predicted": predicted.loc[index],
            "predicted_probability": float(probability_row[ranked[0]]),
            "runner_up": CANONICAL_LABELS[ranked[1]],
            "runner_up_probability": float(probability_row[ranked[1]]),
            "description": row["description"],
            "channel": row["channel"],
            "priority": row["priority"],
        })
    return pd.DataFrame(rows, columns=ERROR_COLUMNS)


def run_experiments(split: TemporalSplit) -> ExperimentResult:
    train_x = model_features(split.train)
    train_y = split.train["category"]
    validation_x = model_features(split.validation)
    validation_y = split.validation["category"]
    table_rows: list[dict[str, Any]] = []
    training_per_class: list[dict[str, Any]] = []
    validation_per_class: list[dict[str, Any]] = []
    validation_confusion: list[dict[str, Any]] = []
    validation_errors: list[pd.DataFrame] = []
    validation_scores: dict[str, dict[str, float]] = {}

    for candidate in CANDIDATES:
        model = build_model(candidate)
        model.fit(train_x, train_y)
        train_probabilities, train_predictions = _probabilities_and_predictions(
            model, train_x
        )
        validation_probabilities, validation_predictions = _probabilities_and_predictions(
            model, validation_x
        )
        train_class_rows, train_metrics = _evaluation_metrics(
            candidate.name, "train", train_y, train_probabilities, train_predictions
        )
        validation_class_rows, validation_metrics = _evaluation_metrics(
            candidate.name,
            "validation",
            validation_y,
            validation_probabilities,
            validation_predictions,
        )
        training_per_class.extend(train_class_rows)
        validation_per_class.extend(validation_class_rows)
        validation_confusion.extend(
            _confusion_rows(
                candidate.name, "validation", validation_y, validation_predictions
            )
        )
        validation_errors.append(_misclassified_rows(
            candidate.name,
            split.validation,
            validation_y,
            validation_probabilities,
            validation_predictions,
        ))
        validation_scores[candidate.name] = validation_metrics
        row: dict[str, Any] = {
            "model": candidate.name,
            "changed_factor": candidate.changed_factor,
            "class_weight": candidate.class_weight or "none",
            "C": candidate.c_value,
            "ngram_range": f"{candidate.ngram_range[0]}-{candidate.ngram_range[1]}",
            "random_state": 42,
            "rationale": candidate.rationale,
        }
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({
            f"validation_{key}": value
            for key, value in validation_metrics.items()
        })
        row["train_validation_gap"] = (
            train_metrics["macro_f1"] - validation_metrics["macro_f1"]
        )
        table_rows.append(row)

    # Deterministic tie-break: keep the original Day 09 configuration when tied.
    selected = max(
        CANDIDATES,
        key=lambda candidate: (
            validation_scores[candidate.name]["macro_f1"],
            validation_scores[candidate.name]["balanced_accuracy"],
            -validation_scores[candidate.name]["log_loss"],
            candidate.name == BASELINE.name,
        ),
    )

    final_train = pd.concat([split.train, split.validation], axis=0)
    final_model = build_model(selected)
    final_model.fit(model_features(final_train), final_train["category"])

    # The test set is touched only for this single final selected model.
    test_x = model_features(split.test)
    test_y = split.test["category"]
    test_probabilities, test_predictions = _probabilities_and_predictions(
        final_model, test_x
    )
    final_test_rows, _ = _evaluation_metrics(
        selected.name, "test", test_y, test_probabilities, test_predictions
    )
    return ExperimentResult(
        experiment_table=pd.DataFrame(table_rows),
        training_per_class=pd.DataFrame(training_per_class, columns=CLASS_METRIC_COLUMNS),
        validation_per_class=pd.DataFrame(
            validation_per_class, columns=CLASS_METRIC_COLUMNS
        ),
        validation_confusion=pd.DataFrame(validation_confusion),
        validation_misclassified=pd.concat(validation_errors, ignore_index=True),
        selected_candidate=selected,
        final_test_metrics=pd.DataFrame(final_test_rows, columns=CLASS_METRIC_COLUMNS),
        final_test_confusion=pd.DataFrame(
            _confusion_rows(selected.name, "test", test_y, test_predictions)
        ),
        final_test_misclassified=_misclassified_rows(
            selected.name, split.test, test_y, test_probabilities, test_predictions
        ),
    )
