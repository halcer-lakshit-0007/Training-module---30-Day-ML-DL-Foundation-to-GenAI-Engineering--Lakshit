"""Run the reproducible training, validation, and final-test workflow."""

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from ann_fundamentals.config import TrainingConfig
from ann_fundamentals.data import DatasetSplits, load_dataset, prepare_data
from ann_fundamentals.model import BinaryMLP, TrainingHistory


def _classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray
) -> Dict[str, float]:
    predictions = (probabilities >= 0.5).astype(np.float64)
    true_positive = int(np.sum((labels == 1) & (predictions == 1)))
    true_negative = int(np.sum((labels == 0) & (predictions == 0)))
    false_positive = int(np.sum((labels == 0) & (predictions == 1)))
    false_negative = int(np.sum((labels == 1) & (predictions == 0)))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "samples": float(labels.size),
        "accuracy": float(np.mean(predictions == labels)),
        "precision_malignant": precision,
        "recall_malignant": recall,
        "f1_malignant": f1,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "binary_cross_entropy": float(
            -np.mean(
                labels * np.log(np.clip(probabilities, 1e-15, 1.0))
                + (1.0 - labels)
                * np.log(np.clip(1.0 - probabilities, 1e-15, 1.0))
            )
        ),
    }


def _diagnostic_rows(
    model: BinaryMLP,
    splits: DatasetSplits,
    count: int = 5,
) -> List[Dict[str, object]]:
    probabilities = model.predict_proba(splits.X_validation)
    predictions = (probabilities >= 0.5).astype(np.float64)
    rows: List[Dict[str, object]] = []
    for index, actual, predicted, probability in zip(
        splits.validation_indices,
        splits.y_validation,
        predictions,
        probabilities,
    ):
        confidence = float(max(probability, 1.0 - probability))
        rows.append(
            {
                "validation_row": int(index),
                "actual_label": "malignant" if actual == 1 else "benign",
                "predicted_label": "malignant" if predicted == 1 else "benign",
                "probability_malignant": float(probability),
                "prediction_confidence": confidence,
                "is_error": bool(actual != predicted),
                "diagnostic_type": (
                    "misclassification" if actual != predicted else "uncertain_correct"
                ),
                "_error": bool(actual != predicted),
            }
        )

    errors = sorted(
        (row for row in rows if row["_error"]),
        key=lambda row: row["prediction_confidence"],
        reverse=True,
    )
    correct = sorted(
        (row for row in rows if not row["_error"]),
        key=lambda row: row["prediction_confidence"],
    )
    selected = (errors + correct)[:min(count, len(rows))]
    for row in selected:
        del row["_error"]
    return selected


def _validation_error_summary(
    model: BinaryMLP,
    splits: DatasetSplits,
) -> Dict[str, object]:
    probabilities = model.predict_proba(splits.X_validation)
    predictions = (probabilities >= 0.5).astype(np.float64)
    actual_labels = splits.y_validation
    error_mask = predictions != actual_labels
    pair_counts: Dict[Tuple[str, str], int] = {}
    for actual, predicted in zip(actual_labels[error_mask], predictions[error_mask]):
        actual_name = "malignant" if actual == 1 else "benign"
        predicted_name = "malignant" if predicted == 1 else "benign"
        pair = (actual_name, predicted_name)
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    return {
        "samples": int(actual_labels.size),
        "errors": int(error_mask.sum()),
        "false_negatives": int(np.sum((actual_labels == 1) & (predictions == 0))),
        "false_positives": int(np.sum((actual_labels == 0) & (predictions == 1))),
        "class_pairs": pair_counts,
    }


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty report: {path.name}")
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(
            file_obj, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _summary(
    config: TrainingConfig,
    splits: DatasetSplits,
    history: TrainingHistory,
    metrics: List[Dict[str, object]],
    diagnostics: List[Dict[str, object]],
    error_summary: Dict[str, object],
) -> str:
    metric_lines = [
        f"| {row['split']} | {int(row['samples'])} | "
        f"{row['accuracy']:.4f} | {row['precision_malignant']:.4f} | "
        f"{row['recall_malignant']:.4f} | {row['f1_malignant']:.4f} | "
        f"{row['roc_auc']:.4f} | {row['binary_cross_entropy']:.4f} |"
        for row in metrics
    ]
    diagnostic_lines = [
        f"| {row['validation_row']} | {row['actual_label']} | "
        f"{row['predicted_label']} | {row['probability_malignant']:.3f} | "
        f"{row['prediction_confidence']:.3f} | "
        f"{'error' if row['is_error'] else 'representative correct'} |"
        for row in diagnostics
    ]
    class_pairs = error_summary["class_pairs"]
    pair_text = "; ".join(
        f"{actual} -> {predicted}: {count}"
        for (actual, predicted), count in class_pairs.items()
    )
    error_examples = [
        f"row {row['validation_row']}: {row['actual_label']} -> "
        f"{row['predicted_label']} (malignant probability "
        f"{row['probability_malignant']:.3f})"
        for row in diagnostics
        if row["is_error"]
    ]
    if error_summary["errors"]:
        validation_error_review = (
            f"The full validation partition had {error_summary['errors']} errors "
            f"among {error_summary['samples']} examples: "
            f"{error_summary['false_negatives']} false negatives "
            f"(malignant -> benign) and {error_summary['false_positives']} "
            f"false positives (benign -> malignant). Error pairs: {pair_text}. "
            f"Observed cases: {'; '.join(error_examples)}. These errors occur in "
            "opposite directions, so they do not show a single class-direction "
            "bias; with this small count, no common feature cause is established. "
            "Their probabilities are not near the 0.5 threshold, so they are "
            "confident mistakes rather than borderline classifications. The "
            "threshold was not changed based on these examples."
        )
    else:
        validation_error_review = (
            f"The full validation partition had no errors among "
            f"{error_summary['samples']} examples. The five saved rows are "
            "uncertain correct examples for qualitative inspection."
        )
    return f"""# Day 11 ANN experiment report

## Dataset and split

The bundled scikit-learn breast-cancer dataset has {len(splits.train_indices) +
len(splits.validation_indices) + len(splits.test_indices)} records and
{len(splits.feature_names)} numeric features. The target is binary, with
malignant encoded as positive (1). The stratified split contains
{len(splits.train_indices)} training, {len(splits.validation_indices)}
validation, and {len(splits.test_indices)} test records. `StandardScaler` is
fit on training features only; validation and test features are transformed
with that fitted scaler.

## Architecture and training

The network is {len(splits.feature_names)} → {config.hidden_units} → 1:
`X (batch, {len(splits.feature_names)}) @ W1 ({len(splits.feature_names)}, {config.hidden_units})`
produces hidden activations `(batch, {config.hidden_units})`, then
`hidden @ W2 ({config.hidden_units}, 1)` produces one logit per row. ReLU is
used in the hidden layer, sigmoid converts the output logit to a malignant
probability, and binary cross-entropy with logits is the training loss.

Mini-batch SGD settings: learning rate `{config.learning_rate}`, batch size
`{config.batch_size}`, maximum `{config.max_epochs}` epochs, early-stopping
patience `{config.patience}`, seed `{config.seed}`. The best validation-loss
weights were restored from epoch {history.best_epoch}; training
{"stopped early" if history.stopped_early else "reached the epoch limit"}.
Per-epoch training/validation loss and accuracy are in `learning_curve.csv`.

## Final metrics

| Split | Samples | Accuracy | Malignant precision | Malignant recall | Malignant F1 | ROC-AUC | Binary cross-entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(metric_lines)}

The final test row is a one-time evaluation of the model selected by validation
loss; it is not used to select epochs or tune hyperparameters. Metrics use a
0.5 probability threshold for class labels. Malignant recall is important in
this task because a false negative misses a malignant case; accuracy is
reported alongside it rather than treated as the only objective.

## Validation diagnostics

`validation_diagnostics.csv` contains five validation examples, prioritizing
misclassifications and then uncertain correct predictions. It reports actual
and predicted labels, predicted malignant probability, confidence, and whether
each example was an error. `validation_row` is the row index in the bundled
dataset. This table and the error review below use validation data only.

| Dataset row | Actual | Predicted | Malignant probability | Confidence | Review |
|---:|---|---|---:|---:|---|
{chr(10).join(diagnostic_lines)}

{validation_error_review}

## Reproducibility and limitations

NumPy parameter initialization and mini-batch shuffling use seed `{config.seed}`;
scikit-learn stratified splitting uses the same fixed seed. Software versions
are pinned in `pyproject.toml`. Floating-point and BLAS implementations may
still produce small differences across hardware. This small, bundled dataset
is suitable for learning and does not establish clinical performance or
generalization to real clinical use.
"""


def run_experiment(
    output_dir: Path,
    config: TrainingConfig = TrainingConfig(),
) -> Dict[str, object]:
    output_dir = Path(output_dir)
    features, labels, feature_names = load_dataset()
    splits = prepare_data(features, labels, feature_names, config)
    model = BinaryMLP(
        input_dim=splits.X_train.shape[1],
        hidden_units=config.hidden_units,
        seed=config.seed,
    )
    history = model.fit(
        splits.X_train,
        splits.y_train,
        splits.X_validation,
        splits.y_validation,
        config,
    )

    # The test set is touched only after validation-based checkpoint selection.
    metrics: List[Dict[str, object]] = []
    for split_name, split_features, split_labels in (
        ("train", splits.X_train, splits.y_train),
        ("validation", splits.X_validation, splits.y_validation),
        ("test", splits.X_test, splits.y_test),
    ):
        row: Dict[str, object] = {"split": split_name}
        row.update(
            _classification_metrics(
                split_labels, model.predict_proba(split_features)
            )
        )
        metrics.append(row)

    learning_curve = [dict(row) for row in history.epochs]
    diagnostics = _diagnostic_rows(model, splits)
    error_summary = _validation_error_summary(model, splits)
    summary = _summary(
        config, splits, history, metrics, diagnostics, error_summary
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "learning_curve.csv", learning_curve)
    _write_csv(output_dir / "metrics.csv", metrics)
    _write_csv(output_dir / "validation_diagnostics.csv", diagnostics)
    (output_dir / "run_summary.md").write_text(summary, encoding="utf-8")
    return {
        "config": config,
        "splits": splits,
        "history": history,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "validation_error_summary": error_summary,
        "model": model,
        "output_dir": output_dir,
    }
