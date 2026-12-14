"""Persist experiment tables and a human-readable report."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ticket_tuning.data import DataQualityError
from ticket_tuning.experiments import ExperimentResult

OUTPUT_FILES = (
    "data_audit.csv",
    "experiment_table.csv",
    "training_per_class.csv",
    "validation_per_class.csv",
    "validation_confusion.csv",
    "validation_misclassified.csv",
    "final_test_metrics.csv",
    "final_test_confusion.csv",
    "final_test_misclassified.csv",
    "performance_report.md",
)


def build_report(
    result: ExperimentResult,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    audit: pd.DataFrame,
) -> str:
    experiment_rows = [
        f"| {row.model} | {row.changed_factor} | {row.train_macro_f1:.3f} | "
        f"{row.validation_macro_f1:.3f} | {row.validation_balanced_accuracy:.3f} | "
        f"{row.train_validation_gap:.3f} |"
        for row in result.experiment_table.itertuples(index=False)
    ]
    selected = result.selected_candidate
    test_metrics = result.final_test_metrics.loc[
        result.final_test_metrics["metric_scope"].eq("overall")
    ].iloc[0]
    reference_row = result.experiment_table.loc[
        result.experiment_table["model"].eq("day09_reference_balanced_c1_bigram"),
    ].iloc[0]
    selected_row = result.experiment_table.loc[
        result.experiment_table["model"].eq(selected.name),
    ].iloc[0]
    test_errors = result.final_test_misclassified
    missing_text_errors = int(
        test_errors["description"].fillna("").astype(str).str.strip().eq("").sum()
    )
    most_confident_error = test_errors.sort_values(
        "predicted_probability", ascending=False
    ).iloc[0] if not test_errors.empty else None
    if most_confident_error is None:
        error_summary = "There were no final-test misclassifications."
    else:
        error_summary = (
            f"The highest-confidence error was {most_confident_error['ticket_id']}: "
            f"actual {most_confident_error['actual']}, predicted "
            f"{most_confident_error['predicted']} at probability "
            f"{most_confident_error['predicted_probability']:.3f}."
        )
    if selected_row["validation_macro_f1"] > reference_row["validation_macro_f1"]:
        validation_conclusion = (
            f"The selected setting improved validation macro-F1 by "
            f"{selected_row['validation_macro_f1'] - reference_row['validation_macro_f1']:.4f} "
            "over the reference."
        )
    elif (
        selected_row["validation_macro_f1"] == reference_row["validation_macro_f1"]
        and selected_row["validation_log_loss"] < reference_row["validation_log_loss"]
    ):
        validation_conclusion = (
            f"The selected setting tied the reference on validation macro-F1 "
            f"({selected_row['validation_macro_f1']:.3f}) and balanced accuracy, "
            f"but reduced log loss from {reference_row['validation_log_loss']:.3f} "
            f"to {selected_row['validation_log_loss']:.3f} and Brier score from "
            f"{reference_row['validation_multiclass_brier_score']:.3f} to "
            f"{selected_row['validation_multiclass_brier_score']:.3f}. It was "
            "selected by the prespecified probability-quality tie-break; this "
            "is not a macro-F1 improvement."
        )
    else:
        validation_conclusion = (
            "No tested change improved the primary validation macro-F1. The "
            "prespecified tie-breaks did not displace the reference."
        )
    selected_gap = result.experiment_table.loc[
        result.experiment_table["model"].eq(selected.name),
        "train_validation_gap",
    ].iloc[0]
    test_rows_audit = [
        f"| {row.check} | {row.value} |"
        for row in audit.itertuples(index=False)
    ]
    return f"""# Day 10 — Improving ML Model Performance

## Experiment protocol

The Day 09 TF-IDF logistic regression is the reference configuration. Each
candidate changes one factor at a time: class weighting, regularization strength
(`C`), or text n-gram range. All candidates use seed 42, identical temporal
partitions, and training-fitted preprocessing. The table records the exact
configuration and validation evidence for every run.

The chronological partitions contain {train_rows} training, {validation_rows}
validation, and {test_rows} test rows. Training macro-F1 and validation macro-F1
are reported to diagnose fit. A large train-validation gap can indicate
overfitting; similarly low scores can indicate underfitting. This simple gap is
a diagnostic, not a formal learning curve.

## Input audit

| Check | Rows |
|---|---:|
{chr(10).join(test_rows_audit)}

Rows with blank IDs, unsupported categories, or invalid dates are excluded.
For repeated IDs, the first row with a valid target and date is retained; an
invalid earlier record does not discard a later usable ticket. Individual
blank descriptions remain empty text vectors. If the complete training text
corpus is tokenless, the pipeline uses a sentinel to avoid empty vocabulary.

## Controlled comparison

| Candidate | Changed factor | Train macro-F1 | Validation macro-F1 | Validation balanced accuracy | Train-validation gap |
|---|---|---:|---:|---:|---:|
{chr(10).join(experiment_rows)}

Per-class validation precision, recall, F1, and support for every candidate are
in `validation_per_class.csv`. Macro-F1 is the selection metric because the
five categories matter equally; balanced accuracy and per-class recall help
surface class-specific trade-offs. `training_per_class.csv` includes class
specific train behavior; `validation_confusion.csv` and
`validation_misclassified.csv` record validation error patterns.

The evaluation CSVs include accuracy, balanced accuracy, macro/weighted/micro
precision-recall-F1, log loss, multiclass Brier score, top-2 accuracy,
Matthews correlation coefficient, and macro one-vs-rest ROC-AUC where every
class is present. Per-class metrics also
include specificity and false-positive/false-negative rates. Undefined ROC-AUC
is reported as blank when a class is absent from an evaluation partition.
Macro averages weight every category equally; weighted averages follow class
support, while micro scores aggregate decisions. Balanced accuracy is the
mean recall over classes present in the evaluation partition; support fields
make absent classes visible. Log loss and Brier score assess probability predictions,
ROC-AUC measures one-vs-rest ranking, and MCC summarizes multiclass agreement.

## Selection and protected test evaluation

Selected only from validation evidence: **`{selected.name}`**. Candidates are
ranked by validation macro-F1, then balanced accuracy, then lower log loss;
the Day 09 reference is the final tie-break. No test
metrics or error examples are computed for unselected candidates. After
selection, the chosen pipeline is refitted on train plus validation, then
evaluated once on the held-out test period.

Final selected-model test results: macro-F1 **{test_metrics['macro_f1']:.3f}**,
balanced accuracy **{test_metrics['balanced_accuracy']:.3f}**, accuracy
**{test_metrics['accuracy']:.3f}**. Per-class metrics and the confusion matrix
are saved in `final_test_metrics.csv` and `final_test_confusion.csv`.
Misclassified final-test tickets are saved to `final_test_misclassified.csv`.
Post-selection error review (not used for tuning): {len(test_errors)} of
{test_rows} test tickets were misclassified; {missing_text_errors} had blank
descriptions. {error_summary}

## Interpretation and limitations

{validation_conclusion} For the selected model, the train-minus-validation
macro-F1 gap was {selected_gap:.3f}; this does not show the usual pattern of a
large training score substantially exceeding validation performance.

An experiment counts as an improvement only if validation evidence supports it;
test results are a one-time estimate of the already selected model. A lower
accuracy model may still be preferable if it improves macro-F1 or recall for a
rare or costly class. Report both the benefit and trade-off; do not claim a
change helped when its validation result does not improve.

The underlying Day 01 data is synthetic and repeats category-specific ticket
templates, so these results do not establish real-world generalization. The
fixed 2025 time boundaries and chosen hyperparameters are specific to this
exercise. No resampling is used; class weights change the training loss and
may improve minority-class recall while reducing precision elsewhere.
"""


def write_outputs(
    source_path: Path,
    output_dir: Path,
    result: ExperimentResult,
    report: str,
    audit: pd.DataFrame,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    source = Path(source_path).resolve()
    resolved_paths: list[Path] = []
    for destination in paths.values():
        resolved = destination.resolve()
        try:
            if resolved == source or (
                destination.exists() and os.path.samefile(destination, source)
            ):
                raise DataQualityError(
                    "Refusing to overwrite input CSV; output aliases the source."
                )
            if resolved in resolved_paths:
                raise DataQualityError("Two experiment outputs resolve to the same path.")
        except FileNotFoundError:
            pass
        resolved_paths.append(resolved)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(paths["data_audit.csv"], index=False)
    result.experiment_table.to_csv(paths["experiment_table.csv"], index=False)
    result.training_per_class.to_csv(
        paths["training_per_class.csv"], index=False, float_format="%.6f"
    )
    result.validation_per_class.to_csv(
        paths["validation_per_class.csv"], index=False, float_format="%.6f"
    )
    result.validation_confusion.to_csv(
        paths["validation_confusion.csv"], index=False
    )
    result.validation_misclassified.to_csv(
        paths["validation_misclassified.csv"], index=False
    )
    result.final_test_metrics.to_csv(
        paths["final_test_metrics.csv"], index=False, float_format="%.6f"
    )
    result.final_test_confusion.to_csv(
        paths["final_test_confusion.csv"], index=False
    )
    result.final_test_misclassified.to_csv(
        paths["final_test_misclassified.csv"], index=False
    )
    paths["performance_report.md"].write_text(report, encoding="utf-8")
    return paths
