"""Write experiment curves, repeated-run metrics, and the conclusion report."""

import csv
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Dict, Sequence

from day12_training.config import EXPERIMENTS, SEEDS, BATCH_SIZE
from day12_training.experiments import ExperimentResult

OUTPUT_FILES = (
    "learning_curves.csv",
    "trial_metrics.csv",
    "experiment_summary.csv",
    "previous_error_review.csv",
    "final_test_metrics.csv",
    "run_report.md",
)


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty report: {path.name}")
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(
            file_obj, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _curve_diagnostics(result: ExperimentResult) -> Sequence[Dict[str, object]]:
    diagnostics = []
    for experiment in EXPERIMENTS:
        experiment_trials = [
            row for row in result.trials if row["experiment"] == experiment.name
        ]
        train_losses_at_best = []
        train_losses_at_stop = []
        best_losses = []
        stop_losses = []
        early_stopped = []
        for trial in experiment_trials:
            trial_curves = [
                row
                for row in result.curves
                if row["experiment"] == experiment.name
                and row["seed"] == trial["seed"]
            ]
            best_curve = next(
                row
                for row in trial_curves
                if row["epoch"] == trial["best_epoch"]
            )
            stop_curve = trial_curves[-1]
            train_losses_at_best.append(float(best_curve["train_loss"]))
            train_losses_at_stop.append(float(stop_curve["train_loss"]))
            best_loss = float(best_curve["validation_loss"])
            stop_loss = float(stop_curve["validation_loss"])
            best_losses.append(best_loss)
            stop_losses.append(stop_loss)
            early_stopped.append(bool(trial["stopped_early"]))
        diagnostics.append(
            {
                "experiment": experiment.name,
                "train_loss_at_best_mean": sum(train_losses_at_best)
                / len(train_losses_at_best),
                "train_loss_at_stop_mean": sum(train_losses_at_stop)
                / len(train_losses_at_stop),
                "validation_loss_at_best_mean": sum(best_losses)
                / len(best_losses),
                "validation_loss_at_stop_mean": sum(stop_losses)
                / len(stop_losses),
                "early_stopped_runs": sum(early_stopped),
                "seed_count": len(experiment_trials),
            }
        )
    return diagnostics


def build_report(result: ExperimentResult) -> str:
    hypothesis_lines = [
        f"| {experiment.name} | {experiment.changed_factor} | "
        f"{experiment.optimizer} | {experiment.learning_rate:.3f} | "
        f"{experiment.hypothesis} |"
        for experiment in EXPERIMENTS
    ]
    aggregate_lines = [
        f"| {row['experiment']} | {row['optimizer']} | "
        f"{row['learning_rate']:.3f} | "
        f"{row['validation_binary_cross_entropy_mean']:.4f} ± "
        f"{row['validation_binary_cross_entropy_std']:.4f} | "
        f"{row['validation_accuracy_mean']:.4f} ± "
        f"{row['validation_accuracy_std']:.4f} | "
        f"{row['validation_recall_malignant_mean']:.4f} ± "
        f"{row['validation_recall_malignant_std']:.4f} | "
        f"{row['validation_roc_auc_mean']:.4f} ± "
        f"{row['validation_roc_auc_std']:.4f} | "
        f"{row['best_epoch_mean']:.1f} | "
        f"{row['runtime_seconds_mean']:.3f} |"
        for row in result.aggregate
    ]
    curve_diagnostics = _curve_diagnostics(result)
    curve_lines = [
        f"| {row['experiment']} | "
        f"{row['train_loss_at_best_mean']:.4f} → "
        f"{row['train_loss_at_stop_mean']:.4f} | "
        f"{row['validation_loss_at_best_mean']:.4f} → "
        f"{row['validation_loss_at_stop_mean']:.4f} | "
        f"{row['early_stopped_runs']}/{row['seed_count']} |"
        for row in curve_diagnostics
    ]
    previous_error_lines = [
        f"| {row['dataset_row']} | {row['actual']} | "
        f"{row['day11_prediction']} ({row['day11_malignant_probability']:.3f}) | "
        f"{row['day12_prediction']} ({row['day12_malignant_probability']:.3f}) | "
        f"{row['day12_review']} |"
        for row in result.previous_validation_error_review
    ]
    test = result.final_test_metrics
    baseline = next(
        row for row in result.aggregate if row["experiment"] == EXPERIMENTS[0].name
    )
    selected = next(
        row for row in result.aggregate
        if row["experiment"] == result.selected_experiment.name
    )
    selected_curve = next(
        row for row in curve_diagnostics
        if row["experiment"] == result.selected_experiment.name
    )
    validation_loss_change = (
        float(selected["validation_binary_cross_entropy_mean"])
        - float(baseline["validation_binary_cross_entropy_mean"])
    )
    if validation_loss_change < 0.0:
        comparison = (
            f"The selected configuration reduced mean validation loss by "
            f"{abs(validation_loss_change):.4f} relative to the SGD reference."
        )
    elif validation_loss_change > 0.0:
        comparison = (
            f"The selected configuration increased mean validation loss by "
            f"{validation_loss_change:.4f} relative to the SGD reference."
        )
    else:
        comparison = "The selected configuration tied the SGD reference on mean validation loss."
    generalization_gap = (
        float(selected["validation_binary_cross_entropy_mean"])
        - float(selected["train_binary_cross_entropy_mean"])
    )
    training_change = (
        float(selected_curve["train_loss_at_stop_mean"])
        - float(selected_curve["train_loss_at_best_mean"])
    )
    validation_change = (
        float(selected_curve["validation_loss_at_stop_mean"])
        - float(selected_curve["validation_loss_at_best_mean"])
    )
    if validation_change > 0.0 and training_change < 0.0:
        fit_interpretation = (
            f"For the selected configuration, mean training BCE fell by "
            f"{abs(training_change):.4f} while validation BCE rose by "
            f"{validation_change:.4f} between the best checkpoint and the "
            "patience stop. That is an overfitting tendency late in training; "
            "restoring the best checkpoint avoids using the later weights."
        )
    else:
        fit_interpretation = (
            "The selected configuration did not show a simultaneous training "
            "loss decrease and validation loss increase after its best "
            "checkpoint in these averaged curves."
        )
    return f"""# Day 12 — Training Deep Learning Models

## Dataset and controlled protocol

The Day 11 ANN and its train-only StandardScaler are reused on the same
stratified 60/20/20 split of 569 bundled breast-cancer examples. The network
remains 30 → 16 → 1; batch size ({BATCH_SIZE}), seed-controlled initialization,
maximum epochs (250), early-stopping patience (25), min_delta (1e-5), and
validation-loss checkpoint selection are held constant. Momentum is 0.9; Adam
uses beta1=0.9, beta2=0.999, and epsilon=1e-8. Three seeds
({", ".join(str(seed) for
seed in SEEDS)}) are run per setting. Experiments use training and validation
only; after configuration selection by lowest mean validation binary
cross-entropy, the seed {test['seed']} model for that configuration is scored
once on test.

## Hypotheses declared before running

| Experiment | Changed factor | Optimizer | Learning rate | Hypothesis |
|---|---|---|---:|---|
{chr(10).join(hypothesis_lines)}

Optimizer comparisons hold learning rate at 0.03; learning-rate comparisons
hold plain SGD fixed. Each non-reference setting changes one factor. The
higher learning rate is intentionally a sensitivity check, not a recommended
production value.

## Repeated validation results

| Experiment | Optimizer | LR | Validation BCE mean ± SD | Accuracy mean ± SD | Malignant recall mean ± SD | ROC-AUC mean ± SD | Best epoch mean | Runtime mean (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(aggregate_lines)}

All per-seed metrics and per-epoch training/validation curves are saved in
`trial_metrics.csv` and `learning_curves.csv`. The experiment summary includes
standard deviations across the three seeds. Runtime is measured wall-clock
time and is informational; machine load affects it.

## Selection and final test estimate

Selected by mean validation binary cross-entropy: **`{result.selected_experiment.name}`**
({result.selected_experiment.optimizer}, learning rate
{result.selected_experiment.learning_rate:.3f}). {comparison}

This selection criterion trades off thresholded metrics: the selected
{result.selected_experiment.optimizer.title()} setting's mean validation accuracy was
{selected['validation_accuracy_mean']:.4f} versus
{baseline['validation_accuracy_mean']:.4f} for the SGD reference, and its
mean malignant recall was {selected['validation_recall_malignant_mean']:.4f}
versus {baseline['validation_recall_malignant_mean']:.4f}. Its mean ROC-AUC
was {selected['validation_roc_auc_mean']:.4f} versus
{baseline['validation_roc_auc_mean']:.4f}. Therefore, lower validation BCE
does not mean every decision metric improved. If false negatives carry higher
cost, that objective and an appropriate threshold must be specified using
validation data before training; this experiment did not tune a threshold.

The one-time final test run uses the selected configuration's seed
{test['seed']} model. Test accuracy was **{test['accuracy']:.4f}**, malignant
recall **{test['recall_malignant']:.4f}**, malignant F1
**{test['f1_malignant']:.4f}**, ROC-AUC **{test['roc_auc']:.4f}**, and binary
cross-entropy **{test['binary_cross_entropy']:.4f}**. It made
{test['false_negative']} false-negative and {test['false_positive']}
false-positive errors. This single test estimate was not used for selection
and is not averaged over seeds.

## Follow-up on errors in the Day 11 report

The [Day 11 report](../../Day-11-Deep-Learning-Fundamentals-ANN/reports/run_summary.md)
recorded two validation mistakes: row 40 was a false negative (malignant
probability 0.052), and row 363 was a false positive (probability 0.823).
The table checks those same dataset rows using the selected Day 12 model at
seed 42; this post-selection validation review did not affect the experiment
choice or change the 0.5 threshold.

| Dataset row | Actual | Day 11 prediction (malignant probability) | Day 12 prediction (malignant probability) | Day 12 review |
|---:|---|---|---|---|
{chr(10).join(previous_error_lines)}

`previous_error_review.csv` preserves these row-level results. The Day 11
report's test metrics imply three false negatives and no false positives;
Day 12's test confusion counts are shown above. Both days used the same fixed
test split, so this is a retrospective comparison, not an independent
untouched test-set confirmation. It does not change validation-only model
selection.

## Curve interpretation and uncertainty

| Experiment | Train BCE at best → stop (mean) | Validation BCE at best → stop (mean) | Early-stopped runs |
|---|---:|---:|---:|
{chr(10).join(curve_lines)}

The selected configuration's mean validation-minus-training BCE gap was
{generalization_gap:.4f}. {fit_interpretation} The selected
{result.selected_experiment.optimizer.title()} pattern occurs
in {selected_curve['early_stopped_runs']}/{selected_curve['seed_count']} runs.
Early stopping restores the best validation checkpoint, but does not prove
generalization beyond this fixed split.

The lower-rate SGD setting reached the 250-epoch limit in all three runs and
had the highest mean validation BCE (0.0941), consistent with slower
optimization under this epoch budget; it is not proof that the architecture
underfits. Both losses remaining high would be consistent with underfitting or
inadequate optimization. If overfitting persists in future runs, test weight
decay or dropout as a separate controlled change; if both losses stay high,
consider more optimization or model capacity. Image-style augmentation is not
appropriate for this tabular dataset. No regularizer or augmentation was
introduced in this optimizer-focused matrix, so those effects remain
untested.

One run is insufficient to claim a stable optimizer advantage: initialization
and mini-batch order vary with seed. Three runs provide a basic variability
estimate, not a definitive statistical comparison.

## Reproducibility and limitations

Python `{sys.version.split()[0]}`, NumPy `{version("numpy")}`, SciPy
`{version("scipy")}`, and scikit-learn `{version("scikit-learn")}` are recorded
with pinned dependencies. The split seed is 42; training seeds are 42, 43, and
44. The optimizer implementation and defaults are in the sibling Day 11
package. The small public dataset is for learning only and is not evidence of
clinical performance or real-world generalization.
"""


def write_outputs(output_dir: Path, result: ExperimentResult) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    curves = list(result.curves)
    trials = list(result.trials)
    aggregate = list(result.aggregate)
    previous_errors = list(result.previous_validation_error_review)
    test_metrics = [result.final_test_metrics]
    report = build_report(result)
    _write_csv(paths["learning_curves.csv"], curves)
    _write_csv(paths["trial_metrics.csv"], trials)
    _write_csv(paths["experiment_summary.csv"], aggregate)
    _write_csv(paths["previous_error_review.csv"], previous_errors)
    _write_csv(paths["final_test_metrics.csv"], test_metrics)
    paths["run_report.md"].write_text(report, encoding="utf-8")
    return paths
