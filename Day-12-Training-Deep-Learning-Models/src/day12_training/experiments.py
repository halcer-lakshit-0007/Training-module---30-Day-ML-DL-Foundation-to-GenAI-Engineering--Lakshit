"""Repeated, validation-led optimizer and learning-rate comparisons."""

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from ann_fundamentals.data import DatasetSplits
from ann_fundamentals.model import BinaryMLP

from day12_training.config import (
    BATCH_SIZE,
    EXPERIMENTS,
    SEEDS,
    ExperimentConfig,
    training_config,
)

DAY11_VALIDATION_ERRORS = (
    (40, "malignant", "benign", 0.052),
    (363, "benign", "malignant", 0.823),
)

AGGREGATE_METRICS = (
    "validation_binary_cross_entropy",
    "validation_accuracy",
    "validation_precision_malignant",
    "validation_recall_malignant",
    "validation_f1_malignant",
    "validation_roc_auc",
    "train_binary_cross_entropy",
    "best_epoch",
    "runtime_seconds",
)


@dataclass(frozen=True)
class ExperimentResult:
    trials: Tuple[Dict[str, object], ...]
    curves: Tuple[Dict[str, object], ...]
    aggregate: Tuple[Dict[str, object], ...]
    selected_experiment: ExperimentConfig
    previous_validation_error_review: Tuple[Dict[str, object], ...]
    final_test_metrics: Dict[str, object]


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> Dict[str, object]:
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.shape != labels.shape or labels.size == 0:
        raise ValueError("labels and probabilities must be non-empty aligned vectors")
    if not np.isfinite(labels).all() or not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("labels must be finite binary values")
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values between 0 and 1")
    predictions = (probabilities >= 0.5).astype(np.float64)
    true_positive = int(np.sum((labels == 1) & (predictions == 1)))
    false_positive = int(np.sum((labels == 0) & (predictions == 1)))
    false_negative = int(np.sum((labels == 1) & (predictions == 0)))
    true_negative = int(np.sum((labels == 0) & (predictions == 0)))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    clipped = np.clip(probabilities, 1e-15, 1.0 - 1e-15)
    return {
        "samples": int(labels.size),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "accuracy": float(np.mean(predictions == labels)),
        "precision_malignant": precision,
        "recall_malignant": recall,
        "f1_malignant": f1,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "binary_cross_entropy": float(
            -np.mean(
                labels * np.log(clipped)
                + (1.0 - labels) * np.log(1.0 - clipped)
            )
        ),
    }


def aggregate_trials(
    trials: Sequence[Dict[str, object]],
) -> Tuple[Dict[str, object], ...]:
    aggregate_rows: List[Dict[str, object]] = []
    for experiment in EXPERIMENTS:
        rows = [row for row in trials if row["experiment"] == experiment.name]
        if not rows:
            raise ValueError(f"no trial results found for {experiment.name}")
        row: Dict[str, object] = {
            "experiment": experiment.name,
            "optimizer": experiment.optimizer,
            "learning_rate": experiment.learning_rate,
            "changed_factor": experiment.changed_factor,
            "seed_count": len(rows),
        }
        for metric in AGGREGATE_METRICS:
            values = np.asarray([float(result[metric]) for result in rows])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        aggregate_rows.append(row)
    return tuple(aggregate_rows)


def select_experiment(
    aggregate: Sequence[Dict[str, object]],
) -> str:
    if not aggregate:
        raise ValueError("cannot select from an empty experiment summary")
    return min(
        aggregate,
        key=lambda row: (
            float(row["validation_binary_cross_entropy_mean"]),
            -float(row["validation_roc_auc_mean"]),
            str(row["experiment"]),
        ),
    )["experiment"]


def evaluate_final_test(
    model: BinaryMLP,
    splits: DatasetSplits,
) -> Dict[str, object]:
    probabilities = model.predict_proba(splits.X_test)
    metrics = classification_metrics(splits.y_test, probabilities)
    return {"split": "test", **metrics}


def review_previous_validation_errors(
    model: BinaryMLP,
    splits: DatasetSplits,
) -> Tuple[Dict[str, object], ...]:
    probabilities = model.predict_proba(splits.X_validation)
    review_rows = []
    for dataset_row, expected_actual, previous_prediction, previous_probability in (
        DAY11_VALIDATION_ERRORS
    ):
        positions = np.flatnonzero(splits.validation_indices == dataset_row)
        if positions.size != 1:
            raise ValueError(
                f"Day 11 validation row {dataset_row} is not in this validation split"
            )
        position = int(positions[0])
        actual = "malignant" if splits.y_validation[position] == 1.0 else "benign"
        if actual != expected_actual:
            raise ValueError(
                f"Day 11 validation row {dataset_row} target does not match its report"
            )
        probability = float(probabilities[position])
        prediction = "malignant" if probability >= 0.5 else "benign"
        review_rows.append(
            {
                "dataset_row": dataset_row,
                "actual": actual,
                "day11_prediction": previous_prediction,
                "day11_malignant_probability": previous_probability,
                "day12_prediction": prediction,
                "day12_malignant_probability": probability,
                "day12_review": "still misclassified" if prediction != actual else "correct",
            }
        )
    return tuple(review_rows)


def run_experiments(
    splits: DatasetSplits,
) -> ExperimentResult:
    trial_rows: List[Dict[str, object]] = []
    curve_rows: List[Dict[str, object]] = []
    models: Dict[Tuple[str, int], BinaryMLP] = {}

    for experiment in EXPERIMENTS:
        for seed in SEEDS:
            config = training_config(experiment, seed)
            model = BinaryMLP(
                input_dim=splits.X_train.shape[1],
                hidden_units=config.hidden_units,
                seed=seed,
            )
            started = perf_counter()
            history = model.fit(
                splits.X_train,
                splits.y_train,
                splits.X_validation,
                splits.y_validation,
                config,
            )
            runtime = perf_counter() - started
            train_metrics = classification_metrics(
                splits.y_train, model.predict_proba(splits.X_train)
            )
            validation_metrics = classification_metrics(
                splits.y_validation, model.predict_proba(splits.X_validation)
            )
            trial_rows.append(
                {
                    "experiment": experiment.name,
                    "optimizer": experiment.optimizer,
                    "learning_rate": experiment.learning_rate,
                    "batch_size": BATCH_SIZE,
                    "seed": seed,
                    "best_epoch": history.best_epoch,
                    "epochs_run": len(history.epochs),
                    "stopped_early": history.stopped_early,
                    "runtime_seconds": runtime,
                    "train_binary_cross_entropy": train_metrics[
                        "binary_cross_entropy"
                    ],
                    "validation_binary_cross_entropy": validation_metrics[
                        "binary_cross_entropy"
                    ],
                    "validation_accuracy": validation_metrics["accuracy"],
                    "validation_precision_malignant": validation_metrics[
                        "precision_malignant"
                    ],
                    "validation_recall_malignant": validation_metrics[
                        "recall_malignant"
                    ],
                    "validation_f1_malignant": validation_metrics[
                        "f1_malignant"
                    ],
                    "validation_roc_auc": validation_metrics["roc_auc"],
                }
            )
            for epoch in history.epochs:
                curve_rows.append(
                    {
                        "experiment": experiment.name,
                        "optimizer": experiment.optimizer,
                        "learning_rate": experiment.learning_rate,
                        "batch_size": BATCH_SIZE,
                        "seed": seed,
                        "epoch": int(epoch["epoch"]),
                        "train_loss": epoch["train_loss"],
                        "validation_loss": epoch["validation_loss"],
                        "train_accuracy": epoch["train_accuracy"],
                        "validation_accuracy": epoch["validation_accuracy"],
                    }
                )
            models[(experiment.name, seed)] = model

    aggregate = aggregate_trials(trial_rows)
    selected_name = select_experiment(aggregate)
    selected_experiment = next(
        experiment for experiment in EXPERIMENTS if experiment.name == selected_name
    )
    selected_model = models[(selected_name, SEEDS[0])]
    previous_error_review = review_previous_validation_errors(selected_model, splits)
    test_metrics = evaluate_final_test(
        selected_model, splits
    )
    return ExperimentResult(
        trials=tuple(trial_rows),
        curves=tuple(curve_rows),
        aggregate=aggregate,
        selected_experiment=selected_experiment,
        previous_validation_error_review=previous_error_review,
        final_test_metrics={
            "experiment": selected_name,
            "optimizer": selected_experiment.optimizer,
            "learning_rate": selected_experiment.learning_rate,
            "seed": SEEDS[0],
            **test_metrics,
        },
    )
