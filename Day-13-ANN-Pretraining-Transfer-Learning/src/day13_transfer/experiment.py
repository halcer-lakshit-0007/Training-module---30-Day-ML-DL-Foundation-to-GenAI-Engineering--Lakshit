"""Pretrain an ANN and compare frozen, fine-tuned, and scratch strategies."""

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from ann_fundamentals.model import BinaryMLP

from day13_transfer.config import (
    HIDDEN_UNITS,
    SEEDS,
    STRATEGIES,
    Strategy,
    training_config,
)
from day13_transfer.data import TransferSplits

TARGET_METRICS = (
    "binary_cross_entropy",
    "accuracy",
    "precision_positive",
    "recall_positive",
    "f1_positive",
    "roc_auc",
)


@dataclass(frozen=True)
class TransferResult:
    trials: Tuple[Dict[str, object], ...]
    source_trials: Tuple[Dict[str, object], ...]
    curves: Tuple[Dict[str, object], ...]
    summary: Tuple[Dict[str, object], ...]
    test_predictions: Tuple[Dict[str, object], ...]


def binary_metrics(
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
        "precision_positive": precision,
        "recall_positive": recall,
        "f1_positive": f1,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "binary_cross_entropy": float(
            -np.mean(
                labels * np.log(clipped)
                + (1.0 - labels) * np.log(1.0 - clipped)
            )
        ),
    }


def _record_curves(
    output: List[Dict[str, object]],
    history,
    *,
    phase: str,
    strategy: str,
    seed: int,
) -> None:
    for epoch in history.epochs:
        output.append(
            {
                "phase": phase,
                "strategy": strategy,
                "seed": seed,
                "epoch": int(epoch["epoch"]),
                "train_loss": epoch["train_loss"],
                "validation_loss": epoch["validation_loss"],
                "train_accuracy": epoch["train_accuracy"],
                "validation_accuracy": epoch["validation_accuracy"],
                "best_epoch": history.best_epoch,
                "stopped_early": history.stopped_early,
            }
        )


def _copy_pretrained_hidden(
    target_model: BinaryMLP,
    source_model: BinaryMLP,
) -> None:
    if (
        target_model.input_dim != source_model.input_dim
        or target_model.hidden_units != source_model.hidden_units
    ):
        raise ValueError("source and target ANN hidden-layer shapes must match")
    target_model.W1 = source_model.W1.copy()
    target_model.b1 = source_model.b1.copy()


def summarize_trials(
    trials: Tuple[Dict[str, object], ...],
) -> Tuple[Dict[str, object], ...]:
    rows = []
    for strategy in STRATEGIES:
        strategy_trials = [
            trial for trial in trials if trial["strategy"] == strategy.name
        ]
        if not strategy_trials:
            raise ValueError(f"no target trials found for {strategy.name}")
        summary: Dict[str, object] = {
            "strategy": strategy.name,
            "description": strategy.description,
            "seed_count": len(strategy_trials),
            "target_train_samples": strategy_trials[0]["target_train_samples"],
            "target_validation_samples": strategy_trials[0][
                "target_validation_samples"
            ],
            "pretrained_hidden_layer": strategy.uses_pretrained_hidden,
            "hidden_layer_trainable": strategy.train_hidden_layer,
        }
        for split in ("validation", "test"):
            for metric in TARGET_METRICS:
                values = np.asarray(
                    [float(trial[f"{split}_{metric}"]) for trial in strategy_trials]
                )
                summary[f"{split}_{metric}_mean"] = float(values.mean())
                summary[f"{split}_{metric}_std"] = (
                    float(values.std(ddof=1)) if values.size > 1 else 0.0
                )
        summary["best_epoch_mean"] = float(
            np.mean([float(trial["best_epoch"]) for trial in strategy_trials])
        )
        summary["runtime_seconds_mean"] = float(
            np.mean([float(trial["runtime_seconds"]) for trial in strategy_trials])
        )
        rows.append(summary)
    return tuple(rows)


def run_transfer_experiment(splits: TransferSplits) -> TransferResult:
    trials: List[Dict[str, object]] = []
    source_trials: List[Dict[str, object]] = []
    curves: List[Dict[str, object]] = []
    test_predictions: List[Dict[str, object]] = []

    for seed in SEEDS:
        source_model = BinaryMLP(input_dim=64, hidden_units=HIDDEN_UNITS, seed=seed)
        source_config = training_config(seed, target=False)
        started = perf_counter()
        source_history = source_model.fit(
            splits.X_source_train,
            splits.y_source_train,
            splits.X_source_validation,
            splits.y_source_validation,
            source_config,
        )
        source_runtime = perf_counter() - started
        source_validation = binary_metrics(
            splits.y_source_validation,
            source_model.predict_proba(splits.X_source_validation),
        )
        source_trials.append(
            {
                "seed": seed,
                "source_task": "odd_vs_even",
                "source_train_samples": len(splits.y_source_train),
                "source_validation_samples": len(splits.y_source_validation),
                "validation_accuracy": source_validation["accuracy"],
                "validation_binary_cross_entropy": source_validation[
                    "binary_cross_entropy"
                ],
                "best_epoch": source_history.best_epoch,
                "runtime_seconds": source_runtime,
            }
        )
        _record_curves(
            curves,
            source_history,
            phase="pretraining",
            strategy="source_odd_vs_even",
            seed=seed,
        )

        for strategy in STRATEGIES:
            target_seed = seed + 100
            model = BinaryMLP(
                input_dim=64,
                hidden_units=HIDDEN_UNITS,
                seed=target_seed,
            )
            if strategy.uses_pretrained_hidden:
                _copy_pretrained_hidden(model, source_model)
            config = training_config(
                target_seed,
                target=True,
                train_hidden_layer=strategy.train_hidden_layer,
            )
            started = perf_counter()
            history = model.fit(
                splits.X_target_train,
                splits.y_target_train,
                splits.X_target_validation,
                splits.y_target_validation,
                config,
            )
            runtime = perf_counter() - started
            validation_metrics = binary_metrics(
                splits.y_target_validation,
                model.predict_proba(splits.X_target_validation),
            )
            test_probabilities = model.predict_proba(splits.X_target_test)
            test_metrics = binary_metrics(splits.y_target_test, test_probabilities)
            trials.append(
                {
                    "strategy": strategy.name,
                    "description": strategy.description,
                    "seed": seed,
                    "source_seed": seed,
                    "target_model_seed": target_seed,
                    "pretrained_hidden_layer": strategy.uses_pretrained_hidden,
                    "hidden_layer_trainable": strategy.train_hidden_layer,
                    "target_train_samples": len(splits.y_target_train),
                    "target_validation_samples": len(splits.y_target_validation),
                    "target_test_samples": len(splits.y_target_test),
                    "best_epoch": history.best_epoch,
                    "epochs_run": len(history.epochs),
                    "stopped_early": history.stopped_early,
                    "runtime_seconds": runtime,
                    **{
                        f"validation_{metric}": value
                        for metric, value in validation_metrics.items()
                        if metric in TARGET_METRICS
                    },
                    **{
                        f"test_{metric}": value
                        for metric, value in test_metrics.items()
                    },
                }
            )
            predictions = (test_probabilities >= 0.5).astype(np.int64)
            for row, actual, probability, predicted in zip(
                splits.target_test_indices,
                splits.y_target_test,
                test_probabilities,
                predictions,
            ):
                test_predictions.append(
                    {
                        "strategy": strategy.name,
                        "seed": seed,
                        "dataset_row": int(row),
                        "actual_digit_8": int(actual),
                        "predicted_digit_8": int(predicted),
                        "probability_digit_8": float(probability),
                        "is_error": bool(predicted != int(actual)),
                    }
                )
            _record_curves(
                curves,
                history,
                phase="target_training",
                strategy=strategy.name,
                seed=seed,
            )

    trial_tuple = tuple(trials)
    return TransferResult(
        trials=trial_tuple,
        source_trials=tuple(source_trials),
        curves=tuple(curves),
        summary=summarize_trials(trial_tuple),
        test_predictions=tuple(test_predictions),
    )
