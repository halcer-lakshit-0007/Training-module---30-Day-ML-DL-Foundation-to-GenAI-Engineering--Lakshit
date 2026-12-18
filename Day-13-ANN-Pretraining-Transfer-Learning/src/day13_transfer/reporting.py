"""Persist transfer-learning metrics, curves, provenance, and conclusions."""

import csv
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, Sequence

from day13_transfer.config import (
    MAX_EPOCHS,
    MIN_DELTA,
    PATIENCE,
    SEEDS,
    SOURCE_BATCH_SIZE,
    SOURCE_TASK_NAME,
    STRATEGIES,
    TARGET_BATCH_SIZE,
    TARGET_TASK_NAME,
)
from day13_transfer.data import TransferSplits
from day13_transfer.experiment import TransferResult

OUTPUT_FILES = (
    "experiment_summary.csv",
    "trial_metrics.csv",
    "source_pretraining_metrics.csv",
    "learning_curves.csv",
    "test_predictions.csv",
    "data_split_manifest.csv",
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


def _build_report(result: TransferResult, splits: TransferSplits) -> str:
    summary_lines = [
        f"| {row['strategy']} | "
        f"{row['validation_binary_cross_entropy_mean']:.4f} ± "
        f"{row['validation_binary_cross_entropy_std']:.4f} | "
        f"{row['validation_accuracy_mean']:.4f} ± "
        f"{row['validation_accuracy_std']:.4f} | "
        f"{row['validation_recall_positive_mean']:.4f} ± "
        f"{row['validation_recall_positive_std']:.4f} | "
        f"{row['test_binary_cross_entropy_mean']:.4f} ± "
        f"{row['test_binary_cross_entropy_std']:.4f} | "
        f"{row['test_accuracy_mean']:.4f} ± "
        f"{row['test_accuracy_std']:.4f} | "
        f"{row['test_recall_positive_mean']:.4f} ± "
        f"{row['test_recall_positive_std']:.4f} | "
        f"{row['best_epoch_mean']:.1f} | "
        f"{row['runtime_seconds_mean']:.3f} |"
        for row in result.summary
    ]
    strategy_lines = [
        f"| {strategy.name} | {strategy.description} | "
        f"{'yes' if strategy.uses_pretrained_hidden else 'no'} | "
        f"{'yes' if strategy.train_hidden_layer else 'no'} |"
        for strategy in STRATEGIES
    ]
    source_accuracy = sum(
        float(row["validation_accuracy"]) for row in result.source_trials
    ) / len(result.source_trials)
    source_bce = sum(
        float(row["validation_binary_cross_entropy"])
        for row in result.source_trials
    ) / len(result.source_trials)
    summary_by_strategy = {
        str(row["strategy"]): row for row in result.summary
    }
    scratch_summary = summary_by_strategy["scratch"]
    frozen_summary = summary_by_strategy["frozen_features"]
    fine_tuning_summary = summary_by_strategy["fine_tuning"]
    result_conclusion = (
        f"On this fixed split, scratch and fine-tuning both had mean test "
        f"accuracy {scratch_summary['test_accuracy_mean']:.4f} and "
        f"{fine_tuning_summary['test_accuracy_mean']:.4f}; fine-tuning's "
        f"mean test BCE was {fine_tuning_summary['test_binary_cross_entropy_mean']:.4f} "
        f"versus {scratch_summary['test_binary_cross_entropy_mean']:.4f} for "
        f"scratch. Frozen-feature transfer had mean test accuracy "
        f"{frozen_summary['test_accuracy_mean']:.4f} and mean test BCE "
        f"{frozen_summary['test_binary_cross_entropy_mean']:.4f}. Thus these "
        "runs show no test-accuracy gain from transfer over scratch, while "
        "the frozen representation performed worse on this target. The test "
        "set is small and easy for these classes, so this is not evidence "
        "about broader transfer-learning performance."
    )
    target_test_n = len(splits.y_target_test)
    train_0 = _count_equal(splits.y_target_train, 0)
    train_8 = _count_equal(splits.y_target_train, 1)
    validation_0 = _count_equal(splits.y_target_validation, 0)
    validation_8 = _count_equal(splits.y_target_validation, 1)
    test_0 = _count_equal(splits.y_target_test, 0)
    test_8 = _count_equal(splits.y_target_test, 1)
    scratch_trials = {
        int(row["seed"]): row
        for row in result.trials
        if row["strategy"] == "scratch"
    }
    paired_lines = []
    paired_findings = []
    for strategy in STRATEGIES:
        strategy_trials = [
            row for row in result.trials if row["strategy"] == strategy.name
        ]
        accuracy_deltas = [
            float(row["test_accuracy"])
            - float(scratch_trials[int(row["seed"])]["test_accuracy"])
            for row in strategy_trials
        ]
        bce_deltas = [
            float(row["test_binary_cross_entropy"])
            - float(scratch_trials[int(row["seed"])]["test_binary_cross_entropy"])
            for row in strategy_trials
        ]
        nondecreasing_accuracy = sum(float(delta) >= 0.0 for delta in accuracy_deltas)
        paired_lines.append(
            f"| {strategy.name} | {mean(accuracy_deltas):+.4f} ± "
            f"{stdev(accuracy_deltas):.4f} | {mean(bce_deltas):+.4f} ± "
            f"{stdev(bce_deltas):.4f} | "
            f"{nondecreasing_accuracy}/{len(accuracy_deltas)} |"
        )
        if strategy.name != "scratch":
            paired_findings.append(
                f"- **{strategy.name}:** paired mean test accuracy difference "
                f"{mean(accuracy_deltas):+.4f} (SD {stdev(accuracy_deltas):.4f}) "
                f"and test BCE difference {mean(bce_deltas):+.4f} "
                f"(SD {stdev(bce_deltas):.4f}) versus scratch; accuracy was "
                f"no lower in {nondecreasing_accuracy}/3 matched seeds."
            )
    prediction_errors = []
    for strategy in STRATEGIES:
        strategy_predictions = [
            row for row in result.test_predictions
            if row["strategy"] == strategy.name
        ]
        errors_by_seed = []
        misclassified_rows = set()
        for seed in SEEDS:
            seed_errors = [
                row for row in strategy_predictions
                if row["seed"] == seed and row["is_error"]
            ]
            errors_by_seed.append(
                f"{seed}: {len(seed_errors)} "
                f"({', '.join(str(row['dataset_row']) for row in seed_errors) or 'none'})"
            )
            misclassified_rows.update(
                int(row["dataset_row"]) for row in seed_errors
            )
        prediction_errors.append(
            f"| {strategy.name} | {'; '.join(errors_by_seed)} | "
            f"{', '.join(str(row) for row in sorted(misclassified_rows)) or 'none'} |"
        )
    return f"""# Day 13 — ANN Project, Pretraining & Transfer Learning

## End-to-end ANN review

Day 11's [ANN experiment report](../../Day-11-Deep-Learning-Fundamentals-ANN/reports/run_summary.md)
uses a stratified 60/20/20 breast-cancer split, fits `StandardScaler` on
training rows only, trains a 30 → 16 → 1 NumPy ANN with SGD and validation
early stopping, restores the lowest-validation-loss checkpoint, and reports
threshold metrics, ROC-AUC, BCE, and reviewed validation errors. The two
reported validation mistakes were row 40 (false negative) and row 363 (false
positive). Day 11's test score was 0.9737 accuracy, 0.9286 malignant recall,
and 0.9907 ROC-AUC; its confusion counts imply three false negatives and no
false positives. Day 12 rechecked the two validation rows and found both still
misclassified by its selected model. Day 12 also added repeated optimizer/lr
runs and retained those caveats.
This project uses a separate dataset/task for its transfer demonstration.

## Pretraining, transfer and inference

**Pretraining** here means fitting a source-task ANN on
`{SOURCE_TASK_NAME}` digit classification; its learned hidden representation
is then reused for the target task. **Feature extraction** copies that hidden
layer, freezes its weights and biases, replaces the source output layer, and
fits a new target output layer. **Fine-tuning** starts from the same copied
hidden layer but allows its weights to update on target labels.
**Inference** is only a forward pass on an already trained model; it does not
update model parameters.

| Target strategy | Method | Pretrained hidden layer | Hidden layer trainable |
|---|---|---|---|
{chr(10).join(strategy_lines)}

## Data, partitioning and fairness

The target task is `{TARGET_TASK_NAME}` (digit 8 is positive), with only
{train_0} zero and {train_8} eight training labels, and {validation_0} zero
and {validation_8} eight validation labels. The held-out target test set has
{test_0} zeros and {test_8} eights ({target_test_n} total). Inputs are the
same 64 pixel features divided by 16 for all stages. Source pretraining,
target training, target validation, and target test rows are disjoint by
dataset index; the complete partition map is saved in
`data_split_manifest.csv`. Source pretraining uses only the source partition;
it never consumes target-validation or test rows.

All three target strategies receive the exact same 40 labeled target examples,
the same 20 validation examples, architecture (64 → 16 → 1), optimizer,
learning rate (0.03), batch size ({TARGET_BATCH_SIZE}), epoch limit
({MAX_EPOCHS}), patience ({PATIENCE}), min_delta ({MIN_DELTA}), and seeds
({", ".join(str(s) for s in SEEDS)}). The source stage uses the same optimizer
and epoch/stopping limits with batch size {SOURCE_BATCH_SIZE}. The frozen and
fine-tuned approaches differ only in whether the copied hidden layer updates.
Each checkpoint is selected by target validation BCE; the fixed target test
set is evaluated after training for each predeclared strategy and seed. Means
and sample standard deviations summarize the three initializations.

## Results

The source odd/even model achieved mean source-validation accuracy
**{source_accuracy:.4f}** and BCE **{source_bce:.4f}** across seeds. This
measures source-task learning, not transfer success.

| Strategy | Validation BCE mean ± SD | Validation accuracy mean ± SD | Validation recall (8) mean ± SD | Test BCE mean ± SD | Test accuracy mean ± SD | Test recall (8) mean ± SD | Best epoch mean | Runtime mean (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary_lines)}

### Test-set error counts

Each listed strategy and seed was evaluated on the same {target_test_n} test
rows; denominators repeat the same test examples across seeds, not new
independent cases.

| Strategy | Misclassified rows per seed (seed: count, row IDs) | Unique error rows across seeds |
|---|---|---:|
{chr(10).join(prediction_errors)}

### Paired comparison against scratch

These are descriptive paired differences on the fixed test set for each
matching seed; zero accuracy difference means a tie, not evidence that
transfer improved the model.

| Strategy | Test accuracy delta vs scratch (mean ± SD) | Test BCE delta vs scratch (mean ± SD) | Seeds with accuracy >= scratch |
|---|---:|---:|---:|
{chr(10).join(paired_lines)}

{chr(10).join(paired_findings)}

`trial_metrics.csv`, `learning_curves.csv`, and `test_predictions.csv` retain
the per-seed evidence and row-level predictions. A transfer benefit is not claimed unless it is consistent with the
predeclared comparison and its variability. Small test size and repeated
seeds do not establish reliable population-level gains.

## Provenance, license and limitations

- **Dataset:** `sklearn.datasets.load_digits`, included in the pinned
  scikit-learn package; 1,797 labeled 8×8 grayscale digit examples. Labels
  and fixed partitions are recorded in `data_split_manifest.csv`.
- **Pretrained model:** no external checkpoint or pretrained weights were
  downloaded. The source ANN is trained in this project on the recorded
  `source_train` rows for `{SOURCE_TASK_NAME}`; its task, seeds,
  configuration, and validation scores are in
  `source_pretraining_metrics.csv`.
- **Code/dependencies:** local NumPy ANN from Day 11, NumPy
  `{version("numpy")}`, SciPy `{version("scipy")}`, scikit-learn
  `{version("scikit-learn")}`, Python `{sys.version.split()[0]}`. Package
  versions are pinned; exact upstream dataset terms are not inferred from
  the scikit-learn package license.
- **Usage constraint:** this is a learning-only demonstration. Check the
  upstream dataset terms before redistributing the data or using it in a
  commercial setting. No model weights are distributed.
- **Domain shift:** source and target are different label tasks on the same
  small image domain, so this does not evaluate cross-domain transfer. The
  parity objective may learn features that are not useful for distinguishing
  0 from 8. This is intentionally a controlled minimal example, not evidence
  for clinical or production use.

## Conclusion and next steps

{result_conclusion}

Feature extraction is preferable when target labels or compute are scarce
and the source representation is relevant. Fine-tuning is an option when
some target labels and compute exist to adapt to a related target task. Domain
shift is a change in the input distribution, label semantics, or both; it can
make source features less useful. Before making a transfer claim, repeat with
adequate data, prespecify the metric, compare against a same-data scratch
baseline, inspect uncertainty and errors, and preserve a genuinely untouched
test set.
"""


def _count_equal(values: Iterable[float], positive: int) -> int:
    return sum(int(value == positive) for value in values)

def write_outputs(
    output_dir: Path,
    result: TransferResult,
    splits: TransferSplits,
) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    _write_csv(paths["experiment_summary.csv"], list(result.summary))
    _write_csv(paths["trial_metrics.csv"], list(result.trials))
    _write_csv(paths["source_pretraining_metrics.csv"], list(result.source_trials))
    _write_csv(paths["learning_curves.csv"], list(result.curves))
    _write_csv(paths["test_predictions.csv"], list(result.test_predictions))
    _write_csv(paths["data_split_manifest.csv"], list(splits.manifest))
    paths["run_report.md"].write_text(
        _build_report(result, splits),
        encoding="utf-8",
    )
    return paths
