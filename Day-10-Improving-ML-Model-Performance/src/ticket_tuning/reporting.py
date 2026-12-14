"""Persist experiment tables and a human-readable report."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ticket_tuning.data import DataQualityError
from ticket_tuning.experiments import ExperimentResult

OUTPUT_FILES = (
    "experiment_table.csv",
    "validation_per_class.csv",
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
) -> str:
    experiment_rows = [
        f"| {row.model} | {row.changed_factor} | {row.train_macro_f1:.3f} | "
        f"{row.validation_macro_f1:.3f} | {row.validation_balanced_accuracy:.3f} | "
        f"{row.train_validation_gap:.3f} |"
        for row in result.experiment_table.itertuples(index=False)
    ]
    selected = result.selected_candidate
    test_macro = result.final_test_metrics.loc[
        result.final_test_metrics["class"].eq("__macro__")
    ].iloc[0]
    reference_score = result.experiment_table.loc[
        result.experiment_table["model"].eq("day09_reference_balanced_c1_bigram"),
        "validation_macro_f1",
    ].iloc[0]
    selected_score = result.experiment_table.loc[
        result.experiment_table["model"].eq(selected.name),
        "validation_macro_f1",
    ].iloc[0]
    if selected_score > reference_score:
        validation_conclusion = (
            f"The selected setting improved validation macro-F1 by "
            f"{selected_score - reference_score:.4f} over the reference."
        )
    else:
        validation_conclusion = (
            "No tested change improved validation macro-F1 over the Day 09 "
            "reference; the reference remains selected."
        )
    selected_gap = result.experiment_table.loc[
        result.experiment_table["model"].eq(selected.name),
        "train_validation_gap",
    ].iloc[0]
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

## Controlled comparison

| Candidate | Changed factor | Train macro-F1 | Validation macro-F1 | Validation balanced accuracy | Train-validation gap |
|---|---|---:|---:|---:|---:|
{chr(10).join(experiment_rows)}

Per-class validation precision, recall, F1, and support for every candidate are
in `validation_per_class.csv`. Macro-F1 is the selection metric because the
five categories matter equally; balanced accuracy and per-class recall help
surface class-specific trade-offs.

## Selection and protected test evaluation

Selected only from validation evidence: **`{selected.name}`**. The Day 09
reference configuration is retained on an exact validation-score tie. No test
metrics or error examples are computed for unselected candidates. After
selection, the chosen pipeline is refitted on train plus validation, then
evaluated once on the held-out test period.

Final selected-model test results: macro-F1 **{test_macro['f1']:.3f}**,
balanced accuracy **{test_macro['balanced_accuracy']:.3f}**, accuracy
**{test_macro['accuracy']:.3f}**. Per-class metrics and the confusion matrix
are saved in `final_test_metrics.csv` and `final_test_confusion.csv`.
Misclassified final-test tickets are saved to `final_test_misclassified.csv`.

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
    result.experiment_table.to_csv(paths["experiment_table.csv"], index=False)
    result.validation_per_class.to_csv(
        paths["validation_per_class.csv"], index=False, float_format="%.6f"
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
