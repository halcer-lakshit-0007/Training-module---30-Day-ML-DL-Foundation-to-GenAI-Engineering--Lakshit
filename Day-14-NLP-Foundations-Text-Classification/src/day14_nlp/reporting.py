"""Write NLP audits, vector examples, evaluation metrics, and error analysis."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import pandas as pd

from ticket_ml.data import (
    CANONICAL_LABELS,
    DataQualityError,
    PreparedDataset,
    TemporalSplit,
)

from day14_nlp.config import MODEL_SPECS
from day14_nlp.modeling import ExperimentResult

OUTPUT_FILES = (
    "data_quality_audit.csv",
    "text_quality_audit.csv",
    "class_distribution.csv",
    "repeated_descriptions.csv",
    "model_metrics.csv",
    "confusion_matrices.csv",
    "cross_validation.csv",
    "feature_examples.csv",
    "misclassified_examples.csv",
    "experiment_report.md",
)


def _macro_rows(metrics: pd.DataFrame, split_name: str) -> pd.DataFrame:
    return metrics.loc[
        metrics["split"].eq(split_name)
        & metrics["class"].eq("__macro__")
    ]


def build_report(
    prepared: PreparedDataset,
    split: TemporalSplit,
    text_audit: pd.DataFrame,
    class_distribution: pd.DataFrame,
    repeated_descriptions: pd.DataFrame,
    evidence: ExperimentResult,
) -> str:
    train_macro = _macro_rows(evidence.metrics, "validation")
    test_macro = _macro_rows(evidence.metrics, "test")
    validation_lines = [
        f"| {row['model']} | {row['precision']:.3f} | "
        f"{row['recall']:.3f} | {row['f1']:.3f} | "
        f"{row['balanced_accuracy']:.3f} |"
        for _, row in train_macro.iterrows()
    ]
    cv_lines = [
        f"| {row['model']} | {row['folds']} | "
        f"{row['mean_macro_f1']:.3f} | {row['std_macro_f1']:.3f} |"
        for _, row in evidence.cross_validation.iterrows()
    ]
    selected_test = test_macro.iloc[0]
    selected_validation = train_macro.loc[
        train_macro["model"].eq(evidence.selected_model)
    ].iloc[0]
    per_class = evidence.metrics.loc[
        evidence.metrics["split"].eq("test")
        & evidence.metrics["class"].ne("__macro__")
    ]
    per_class_lines = [
        f"| {row['class']} | {row['precision']:.3f} | "
        f"{row['recall']:.3f} | {row['f1']:.3f} | {int(row['support'])} |"
        for _, row in per_class.iterrows()
    ]
    audit_by_scope = text_audit.set_index("scope")
    audit_lines = [
        f"| {scope} | {int(row['rows'])} | "
        f"{int(row['blank_description_rows'])} | "
        f"{int(row['distinct_nonblank_descriptions'])} | "
        f"{int(row['repeated_description_templates'])} | "
        f"{int(row['conflicting_label_templates'])} | "
        f"{int(row['rows_in_conflicting_label_templates'])} |"
        for scope, row in audit_by_scope.iterrows()
    ]
    class_lines = [
        f"| {row['scope']} | {row['category']} | {int(row['ticket_count'])} |"
        for _, row in class_distribution.iterrows()
    ]
    conflict_examples = repeated_descriptions.loc[
        repeated_descriptions["conflicting_labels"]
    ].sort_values(["row_count", "description"], ascending=[False, True])
    conflict_lines = [
        f"| {row['description']!r} | {row['category_counts']} | "
        f"{int(row['row_count'])} |"
        for _, row in conflict_examples.head(8).iterrows()
    ]
    repeat_lines = [
        f"| {row['description']!r} | {row['category_counts']} | "
        f"{int(row['row_count'])} |"
        for _, row in repeated_descriptions.sort_values(
            ["row_count", "description"], ascending=[False, True]
        ).head(8).iterrows()
    ]
    selected_errors = evidence.misclassified
    if selected_errors.empty:
        error_review = f"`{evidence.selected_model}` made no errors on the final test split."
    else:
        pair_counts = selected_errors.groupby(["actual", "predicted"]).size()
        pair_text = "; ".join(
            f"{actual} -> {predicted}: {int(count)}"
            for (actual, predicted), count in pair_counts.items()
        )
        blank_errors = int(selected_errors["description_is_blank"].sum())
        error_examples = "; ".join(
            f"{row.ticket_id} ({row.actual} -> {row.predicted}; "
            f"{'blank text' if row.description_is_blank else repr(row.description)})"
            for row in selected_errors.itertuples(index=False)
        )
        error_review = (
            f"`{evidence.selected_model}` made {len(selected_errors)} errors "
            f"out of {len(split.test)} test rows. Confusions: {pair_text}. "
            f"{blank_errors} errors had blank descriptions. Examples: {error_examples}."
        )
    feature_lines = [
        f"| {row['model']} | {row['ticket_id']} | "
        f"{row['vector_shape']} | {row['nonzero_features']} | "
        f"`{row['top_nonzero_features']}` |"
        for row in evidence.feature_examples.to_dict("records")
    ]
    selected_spec = next(
        spec for spec in MODEL_SPECS if spec.name == evidence.selected_model
    )
    baseline = train_macro.loc[
        train_macro["model"].eq("most_frequent_baseline")
    ].iloc[0]
    choice_text = (
        f"`{evidence.selected_model}` was selected using validation macro-F1 "
        f"({selected_spec.representation}, score "
        f"{selected_validation['f1']:.3f}); "
        f"the most-frequent baseline scored {baseline['f1']:.3f}."
    )
    raw_rows = prepared.raw_rows
    return f"""# Day 14 — NLP Foundations & Text Classification

## Task and data split

Predict one of five canonical ticket categories from the description text
alone. The source contains {raw_rows} rows; {len(prepared.frame)} remain after
the Day 09 ID, label, and date validation workflow. The same chronological
partitions are retained: train before 2025-08-01 ({len(split.train)} rows),
validation from 2025-08-01 through 2025-09-30 ({len(split.validation)} rows),
and test from 2025-10-01 ({len(split.test)} rows). There is no random row
reshuffle. Validation chooses the model; the final test split is evaluated
once, only for the selected model.

The original dataset-generation and preprocessing audit remains in
`data_quality_audit.csv`. This run uses only `description`; it deliberately
does not use channel, priority, IDs, dates, or other metadata as model input.

## Text audit and label quality

| Scope | Rows | Blank descriptions | Unique nonblank text | Repeated templates | Templates with conflicting labels | Rows in conflicting templates |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(audit_lines)}

### Category counts by split

| Split | Category | Tickets |
|---|---|---:|
{chr(10).join(class_lines)}

Empty strings are retained as empty input; they carry no lexical information
and are not replaced with category-specific text. Repeated descriptions are
not deduplicated because each row is a separate ticket. This summary surfaces
repeated exact text whose recorded labels disagree; the labels are not
silently repaired.

### Repeated-description examples

| Exact description | Category counts | Rows |
|---|---|---:|
{chr(10).join(repeat_lines)}

### Conflicting-label examples

| Exact description | Category counts | Rows |
|---|---|---:|
{chr(10).join(conflict_lines)}

Full repeated groups, including ticket IDs and label counts, are in
`repeated_descriptions.csv`. Conflicting labels may represent ambiguous text,
generator template reuse, or label noise; this dataset alone cannot identify
the cause. No test label or text was changed after inspection.

## Preprocessing and vectorization decisions

- Leading/trailing whitespace is stripped by the shared data preparation.
- The vectorizers lowercase text and use the explicit token pattern
  `(?u)\\b\\w\\w+\\b`; punctuation is token boundaries and one-character
  tokens are excluded.
- No stop-word list, stemming, lemmatization, accent stripping, or custom
  normalization is applied. Aggressive normalization can erase negation,
  product identifiers, or short domain terms.
- Count BoW, unigram TF-IDF, and unigram-plus-bigram TF-IDF are compared with
  the same class-balanced logistic regression settings.
- Every vectorizer is inside a scikit-learn `Pipeline`. The vocabulary and
  IDF weights are learned only when each training fold or the full training
  partition is fitted; validation/test strings cannot add vocabulary terms.

The sparse-vector examples below use one nonblank training ticket; full sparse
matrices are not densified or saved.

| Representation | Training ticket | Vector shape | Nonzero values | Largest nonzero terms and weights |
|---|---|---:|---:|---|
{chr(10).join(feature_lines)}

## Hypotheses and validation results

The majority baseline measures the no-text reference. Unigram counts are the
simplest lexical model; TF-IDF may emphasize less-common terms; bigrams may
retain short phrase context. These are comparisons, not assumed outcomes.

| Model | Macro precision | Macro recall | Validation macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
{chr(10).join(validation_lines)}

## Training-only cross-validation

Five-fold stratified cross-validation runs on the training period only. Each
fold fits its own full pipeline and vocabulary. CV is a stability diagnostic,
not the source of the final model choice.

| Model | Folds | Mean macro-F1 | SD |
|---|---:|---:|---:|
{chr(10).join(cv_lines)}

## Model selection and final test evaluation

{choice_text} Ties are resolved by validation balanced accuracy and then model
name in lexical order. The selected model's test macro-F1 was
**{selected_test['f1']:.3f}**, macro precision **{selected_test['precision']:.3f}**,
macro recall **{selected_test['recall']:.3f}**, and balanced accuracy
**{selected_test['balanced_accuracy']:.3f}**. Test metrics did not influence
the choice.

### Selected model final-test per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{chr(10).join(per_class_lines)}

## Misclassified examples

`confusion_matrices.csv` records validation confusions for every candidate
and test confusions for the selected pipeline only. `misclassified_examples.csv`
contains its test errors with ticket ID, actual/predicted label, description,
and a blank-text flag.

{error_review}

These are post-selection test examples. Their patterns are descriptive only:
they are not used to modify labels, vocabulary, preprocessing, or the chosen
model. Blank descriptions cannot support lexical routing. Conflicting
description templates and label noise can make apparent performance
misleading.

## Reproducibility and limitations

The chronological split dates, model specs, vectorizer settings, random
seeds, dependency pins, raw/curated row counts, and per-class supports are
saved with the project. TF-IDF describes term frequency relative to document
frequency in the training corpus; it does not understand meaning or intent.
Stemming/lemmatization can conflate useful distinctions, while no stop-word
removal preserves negation but may keep low-value terms.

The synthetic generator repeats description templates across time and
categories. A chronological split therefore does not measure generalization
to unseen templates. In addition, repeated descriptions have conflicting
labels, so the data contains ambiguity/noise. The experiment is an
interpretable baseline exercise, not evidence of production routing accuracy.
Human review remains necessary.
"""


def write_outputs(
    source_path: Path,
    output_dir: Path,
    prepared_audit: pd.DataFrame,
    text_audit: pd.DataFrame,
    class_distribution: pd.DataFrame,
    repeated_descriptions: pd.DataFrame,
    evidence: ExperimentResult,
    report: str,
) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    source = Path(source_path).resolve()
    for destination in paths.values():
        try:
            if destination.resolve() == source or (
                destination.exists() and os.path.samefile(destination, source)
            ):
                raise DataQualityError(
                    "Refusing to overwrite input CSV; output aliases the source."
                )
        except FileNotFoundError:
            pass
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_audit.to_csv(paths["data_quality_audit.csv"], index=False)
    text_audit.to_csv(paths["text_quality_audit.csv"], index=False)
    class_distribution.to_csv(paths["class_distribution.csv"], index=False)
    repeated_descriptions.to_csv(
        paths["repeated_descriptions.csv"], index=False
    )
    evidence.metrics.to_csv(paths["model_metrics.csv"], index=False, float_format="%.6f")
    evidence.confusion.to_csv(paths["confusion_matrices.csv"], index=False)
    evidence.cross_validation.to_csv(
        paths["cross_validation.csv"], index=False, float_format="%.6f"
    )
    feature_examples = evidence.feature_examples.copy()
    feature_examples["top_nonzero_features"] = feature_examples[
        "top_nonzero_features"
    ].map(json.dumps)
    feature_examples.to_csv(paths["feature_examples.csv"], index=False)
    evidence.misclassified.to_csv(
        paths["misclassified_examples.csv"], index=False
    )
    paths["experiment_report.md"].write_text(report, encoding="utf-8")
    return paths
