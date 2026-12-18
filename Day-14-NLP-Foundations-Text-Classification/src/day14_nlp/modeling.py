"""Train, validate, and inspect text-only classification baselines."""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from ticket_ml.data import CANONICAL_LABELS, TemporalSplit

from day14_nlp.config import (
    CV_FOLDS,
    MODEL_SPECS,
    RANDOM_STATE,
    ModelSpec,
    build_vectorizer,
)


@dataclass(frozen=True)
class ExperimentResult:
    metrics: pd.DataFrame
    confusion: pd.DataFrame
    cross_validation: pd.DataFrame
    misclassified: pd.DataFrame
    feature_examples: pd.DataFrame
    selected_model: str


def build_text_pipeline(spec: ModelSpec) -> Pipeline:
    if spec.name == "most_frequent_baseline":
        raise ValueError("the majority baseline does not use a text pipeline")
    return Pipeline([
        ("vectorizer", build_vectorizer(spec)),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])


def _metric_rows(
    model_name: str,
    split_name: str,
    actual: pd.Series,
    predicted: np.ndarray,
) -> Tuple[list[Dict[str, object]], list[Dict[str, object]]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=list(CANONICAL_LABELS),
        zero_division=0,
    )
    accuracy = float(np.mean(actual.to_numpy() == predicted))
    balanced_accuracy = float(balanced_accuracy_score(actual, predicted))
    metric_rows: list[Dict[str, object]] = []
    for label, p, r, score, count in zip(
        CANONICAL_LABELS, precision, recall, f1, support
    ):
        metric_rows.append({
            "model": model_name,
            "split": split_name,
            "class": label,
            "precision": float(p),
            "recall": float(r),
            "f1": float(score),
            "support": int(count),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
        })
    metric_rows.append({
        "model": model_name,
        "split": split_name,
        "class": "__macro__",
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1_score(
            actual,
            predicted,
            labels=list(CANONICAL_LABELS),
            average="macro",
            zero_division=0,
        )),
        "support": int(len(actual)),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
    })
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(CANONICAL_LABELS),
    )
    confusion_rows = [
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
    return metric_rows, confusion_rows


def _select_model(validation_macro: pd.DataFrame) -> str:
    selected = validation_macro.sort_values(
        ["f1", "balanced_accuracy", "model"],
        ascending=[False, False, True],
    ).iloc[0]
    return str(selected["model"])


def _feature_examples(
    models: Dict[str, object],
    training: pd.DataFrame,
) -> pd.DataFrame:
    sample = training.loc[
        training["description"].fillna("").astype(str).str.strip().ne("")
    ].iloc[0]
    description = str(sample["description"])
    rows = []
    for spec in MODEL_SPECS:
        if spec.name == "most_frequent_baseline":
            continue
        pipeline = models[spec.name]
        vectorizer = pipeline.named_steps["vectorizer"]
        vector = vectorizer.transform([description]).tocsr()
        names = vectorizer.get_feature_names_out()
        order = np.argsort(vector.data)[::-1][:10]
        top_features = [
            {
                "term": str(names[vector.indices[index]]),
                "weight": float(vector.data[index]),
            }
            for index in order
        ]
        rows.append({
            "model": spec.name,
            "ticket_id": str(sample["ticket_id"]),
            "description": description,
            "vector_shape": f"1 x {vector.shape[1]}",
            "nonzero_features": int(vector.nnz),
            "top_nonzero_features": top_features,
        })
    return pd.DataFrame(rows)


def evaluate_text_models(split: TemporalSplit) -> ExperimentResult:
    train_text = split.train["description"].fillna("").astype(str).to_numpy()
    train_labels = split.train["category"].astype(str)
    validation_text = (
        split.validation["description"].fillna("").astype(str).to_numpy()
    )
    validation_labels = split.validation["category"].astype(str)
    test_text = split.test["description"].fillna("").astype(str).to_numpy()
    test_labels = split.test["category"].astype(str)

    models: Dict[str, object] = {
        "most_frequent_baseline": DummyClassifier(strategy="most_frequent")
    }
    models.update({
        spec.name: build_text_pipeline(spec)
        for spec in MODEL_SPECS
        if spec.name != "most_frequent_baseline"
    })

    cross_validation_rows: list[Dict[str, object]] = []
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    for model_name, model in models.items():
        fold_scores = cross_val_score(
            model,
            train_text,
            train_labels,
            cv=cv,
            scoring="f1_macro",
        )
        cross_validation_rows.append({
            "model": model_name,
            "folds": int(len(fold_scores)),
            "mean_macro_f1": float(fold_scores.mean()),
            "std_macro_f1": float(fold_scores.std()),
        })
        model.fit(train_text, train_labels)

    validation_predictions = {
        model_name: model.predict(validation_text)
        for model_name, model in models.items()
    }
    validation_metrics = []
    validation_confusions = []
    for model_name, prediction in validation_predictions.items():
        metric_rows, confusion_rows = _metric_rows(
            model_name,
            "validation",
            validation_labels,
            prediction,
        )
        validation_metrics.extend(metric_rows)
        validation_confusions.extend(confusion_rows)
    validation_macro = pd.DataFrame(validation_metrics)
    validation_macro = validation_macro.loc[
        validation_macro["class"].eq("__macro__")
    ]
    selected_model_name = _select_model(validation_macro)

    test_prediction = models[selected_model_name].predict(test_text)
    test_metrics, test_confusions = _metric_rows(
        selected_model_name,
        "test",
        test_labels,
        test_prediction,
    )
    wrong = test_labels.to_numpy() != test_prediction
    misclassified = split.test.loc[wrong, [
        "ticket_id",
        "created_at",
        "category",
        "description",
    ]].copy()
    misclassified = misclassified.rename(columns={"category": "actual"})
    misclassified["model"] = selected_model_name
    misclassified["predicted"] = test_prediction[wrong]
    misclassified["description_is_blank"] = (
        misclassified["description"].fillna("").astype(str).str.strip().eq("")
    )
    misclassified = misclassified[
        [
            "model",
            "ticket_id",
            "created_at",
            "actual",
            "predicted",
            "description",
            "description_is_blank",
        ]
    ].reset_index(drop=True)

    all_metrics = pd.DataFrame(validation_metrics + test_metrics)
    return ExperimentResult(
        metrics=all_metrics,
        confusion=pd.DataFrame(validation_confusions + test_confusions),
        cross_validation=pd.DataFrame(cross_validation_rows),
        misclassified=misclassified,
        feature_examples=_feature_examples(models, split.train),
        selected_model=selected_model_name,
    )
