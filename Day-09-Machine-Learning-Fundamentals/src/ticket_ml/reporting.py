"""Write baseline scores, confusion matrices, misclassified examples, and report."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import pandas as pd

from ticket_ml.data import DataQualityError, TemporalSplit
from ticket_ml.modeling import ExperimentResult, MODEL_NAMES

OUTPUT_FILES = (
    "data_audit.csv",
    "model_metrics.csv",
    "split_metrics.csv",
    "confusion_matrices.csv",
    "misclassified_examples.csv",
    "cross_validation.csv",
    "experiment_report.md",
)


def _description_overlap(split: TemporalSplit) -> Dict[str, int]:
    train_text = split.train["description"].fillna("").astype(str).str.strip()
    test_text = split.test["description"].fillna("").astype(str).str.strip()
    train_values = set(train_text)
    test_values = set(test_text)
    nonempty_test = test_text.ne("")
    return {
        "distinct_train": len(train_values),
        "distinct_test": len(test_values),
        "distinct_test_seen": len(test_values & train_values),
        "distinct_test_unseen": len(test_values - train_values),
        "test_rows": len(test_text),
        "test_rows_seen": int(test_text.isin(train_values).sum()),
        "nonempty_test_rows": int(nonempty_test.sum()),
        "nonempty_test_rows_seen": int(
            test_text.loc[nonempty_test].isin(train_values - {""}).sum()
        ),
        "blank_test_rows": int((~nonempty_test).sum()),
    }


def build_report(
    raw_rows: int,
    audit: pd.DataFrame,
    split: TemporalSplit,
    evidence: ExperimentResult,
) -> str:
    audit_values = audit.set_index("check")["value"].to_dict()
    macro = evidence.metrics[evidence.metrics["class"].eq("__macro__")]
    metric_lines = [
        f"| {row.model} | {row.split} | {row.precision:.3f} | "
        f"{row.recall:.3f} | {row.f1:.3f} | "
        f"{getattr(row, 'balanced_accuracy', float('nan')):.3f} |"
        for row in macro.itertuples(index=False)
    ]
    cv_lines = [
        f"| {row.model} | {row.fold_count} | "
        f"{row.mean_macro_f1:.3f} | {row.std_macro_f1:.3f} |"
        for row in evidence.cross_validation.itertuples(index=False)
    ] if not evidence.cross_validation.empty else []
    test_per_class = evidence.metrics[
        evidence.metrics["split"].eq("test")
        & evidence.metrics["class"].ne("__macro__")
    ]
    per_class_lines = [
        f"| {row['model']} | {row['class']} | "
        f"{row['precision']:.3f} | {row['recall']:.3f} | "
        f"{row['f1']:.3f} | {row['support']} |"
        for _, row in test_per_class.iterrows()
    ]
    test_macro = evidence.metrics[
        evidence.metrics["class"].eq("__macro__")
        & evidence.metrics["split"].eq("test")
    ]
    validation_macro = evidence.metrics[
        evidence.metrics["class"].eq("__macro__")
        & evidence.metrics["split"].eq("validation")
    ]
    if validation_macro.empty:
        choice_line = "No validation macro-F1 evidence is available for model choice."
    else:
        preferred = validation_macro.loc[validation_macro["f1"].idxmax()]
        baseline = validation_macro.loc[
            validation_macro["model"].eq("most_frequent_baseline")
        ]
        preferred_test = test_macro.loc[
            test_macro["model"].eq(preferred["model"])
        ]
        baseline_score = (
            f"{baseline.iloc[0]['f1']:.3f}" if not baseline.empty else "unavailable"
        )
        test_score = (
            f"{preferred_test.iloc[0]['f1']:.3f}"
            if not preferred_test.empty
            else "unavailable"
        )
        choice_line = (
            f"Chosen only on validation macro-F1: `{preferred['model']}` scored "
            f"{preferred['f1']:.3f}, compared with {baseline_score} for the "
            f"most-frequent baseline. Its test macro-F1 ({test_score}) is reported "
            "after selection as a final estimate, not as selection evidence."
        )
    overlap = _description_overlap(split)
    selected_errors = evidence.misclassified.loc[
        evidence.misclassified["model"].eq(preferred["model"])
    ] if not validation_macro.empty else evidence.misclassified.iloc[0:0]
    if selected_errors.empty:
        selected_error_review = (
            f"`{preferred['model']}` had no final-test misclassifications."
            if not validation_macro.empty
            else "No selected-model final-test error review is available."
        )
    else:
        pair_counts = selected_errors.groupby(["actual", "predicted"]).size()
        pair_text = "; ".join(
            f"{actual} -> {predicted}: {int(count)}"
            for (actual, predicted), count in pair_counts.items()
        )
        blank_count = int(
            selected_errors["description"]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )
        ticket_details = "; ".join(
            f"{row.ticket_id} ({row.actual} -> {row.predicted}; "
            f"{'blank description' if not str(row.description).strip() else repr(row.description)})"
            for row in selected_errors.itertuples(index=False)
        )
        selected_error_review = (
            f"`{preferred['model']}` made {len(selected_errors)} errors out of "
            f"{len(split.test)} final-test tickets. Confusions were {pair_text}. "
            f"{blank_count} of {len(selected_errors)} errors had blank descriptions. "
            f"Examples: {ticket_details}."
        )
    return f"""# Day 09 — Machine Learning Fundamentals

## Task

Train at least two suitable baseline models that predict one of five ticket
categories from intake information: `description`, `channel`, and `priority`.
Macro-F1 is the primary metric because all five classes matter equally.
Precision, recall, confusion matrices, and balanced accuracy provide supporting
evidence. This is a learning experiment, not an automated customer-impacting
decision system.

## Data and split

- Source rows: {raw_rows}; curated rows: {audit_values['retained_rows']}.
- Fixed train period: before 2025-08-01 ({len(split.train)} rows).
- Fixed validation period: 2025-08-01 to 2025-09-30 ({len(split.validation)} rows).
- Fixed final test period: from 2025-10-01 ({len(split.test)} rows).
- The same ticket IDs and split boundaries are used for every model.
- The test split is not used for preprocessing fit, model fit, feature selection,
  or hyperparameter tuning.

## Baseline models

- **Most-frequent baseline:** a naïve `DummyClassifier` that always predicts the
  training-set majority class.
- **TF-IDF logistic regression:** a scikit-learn pipeline combining unigrams and
  bigrams from description text, one-hot channel and priority features, and
  balanced multiclass logistic regression.

Both models receive identical train/validation/test rows. The TF-IDF vocabulary
and categorical encoder are fitted only in a pipeline on training data.

## Aggregate results

| Model | Split | Precision (macro) | Recall (macro) | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|
{chr(10).join(metric_lines)}

## Final-test per-class results

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
{chr(10).join(per_class_lines)}

## Training-only cross-validation

Five-fold shuffled stratified cross-validation is fitted only on the training
period. It estimates stability before comparing the validation and final test
scores; it does not tune or refit on test data.

| Model | Folds | Mean macro-F1 | Std. macro-F1 |
|---|---:|---:|---:|
{chr(10).join(cv_lines)}

Precision is the fraction of tickets predicted into a class that truly belong
there. Recall is the fraction of true class members found by the model.
Macro-F1 is the unweighted mean of the five per-class F1 scores. Balanced
accuracy avoids rewarding success only on more frequent categories.

## Confusion and error analysis

`confusion_matrices.csv` contains all actual/predicted class combinations for
the validation and test periods. `misclassified_examples.csv` contains final-test
examples that each model predicted incorrectly, with ticket ID, actual category,
predicted category, description, channel, and priority.

## Model choice

{choice_line}

## Final-test error review (post-selection)

{selected_error_review}

This is a post-hoc description of the one-time test evaluation; it did not
inform model choice or tuning. Empty descriptions provide no text signal. The
non-empty `T000906` description ("Discount did not apply.") points toward a
different category than its recorded Technical label; this is a text/category
disagreement in the source example, not evidence to relabel test data.

## Description-overlap audit

Exact stripped description strings were compared between the chronological
training and test partitions. There were {overlap['distinct_train']} distinct
training strings and {overlap['distinct_test']} distinct test strings;
{overlap['distinct_test_seen']} of {overlap['distinct_test']} test strings also
occurred in training ({overlap['distinct_test_unseen']} unseen). Among non-empty
test descriptions, {overlap['nonempty_test_rows_seen']} of
{overlap['nonempty_test_rows']} ticket rows reused a training description;
{overlap['blank_test_rows']} test rows had blank descriptions. This temporal
split therefore does not measure performance on unseen description templates.
A grouped-by-description split would be needed to estimate that separately;
the prescribed chronological split is retained here.

## Limitations

The Day 01 generator repeats category-specific description templates. Duplicate
text can therefore make even a simple text model look unusually strong. The
overlap audit above quantifies this limitation. The dataset is suitable for a
controlled baseline exercise, not a claim of production generalization. Fixed
cutoffs are specific to this 2025 sample.
"""


def write_outputs(
    source_path: Path,
    output_dir: Path,
    audit: pd.DataFrame,
    evidence: ExperimentResult,
    report: str | None = None,
) -> dict[str, Path]:
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    source = Path(source_path).resolve()
    for destination in paths.values():
        try:
            if destination.resolve() == source:
                raise DataQualityError(
                    "Refusing to overwrite input CSV; output aliases the source."
                )
            if destination.exists() and os.path.samefile(destination, source):
                raise DataQualityError(
                    "Refusing to overwrite input CSV; output aliases the source."
                )
        except FileNotFoundError:
            pass
    output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(paths["data_audit.csv"], index=False)
    evidence.metrics.to_csv(paths["model_metrics.csv"], index=False, float_format="%.6f")
    split_metrics = evidence.metrics[
        evidence.metrics["class"].eq("__macro__")
    ].copy()
    split_metrics = split_metrics.rename(columns={"f1": "macro_f1"})
    split_metrics["rows"] = split_metrics["support"]
    split_metrics = split_metrics[
        ["model", "split", "rows", "macro_f1", "balanced_accuracy"]
    ]
    split_metrics.to_csv(
        paths["split_metrics.csv"], index=False, float_format="%.6f"
    )
    evidence.confusion.to_csv(paths["confusion_matrices.csv"], index=False)
    evidence.misclassified.to_csv(
        paths["misclassified_examples.csv"], index=False
    )
    if not evidence.cross_validation.empty:
        evidence.cross_validation.to_csv(
            paths["cross_validation.csv"], index=False, float_format="%.6f"
        )
        paths["cross_validation.csv"] = paths["cross_validation.csv"]
    paths["experiment_report.md"].write_text(
        report or "# Day 09 experiment\n",
        encoding="utf-8",
    )
    return paths
