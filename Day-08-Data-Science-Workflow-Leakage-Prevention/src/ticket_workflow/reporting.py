"""Build and persist workflow audit evidence and experiment results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ticket_wrangling.reporting import ensure_outputs_do_not_overwrite_source

from ticket_workflow.data import TemporalSplit

OUTPUT_FILES = ("data_audit.csv", "split_metrics.csv", "workflow_report.md")


def build_report(
    raw_rows: int,
    audit: pd.DataFrame,
    split: TemporalSplit,
    metrics: pd.DataFrame,
) -> str:
    """Render the problem definition, evaluation, and leakage decisions."""
    audit_values = audit.set_index("check")["value"].to_dict()
    metric_lines = [
        f"| {row.model} | {row.split} | {row.rows} | "
        f"{row.macro_f1:.3f} | {row.balanced_accuracy:.3f} |"
        for row in metrics.itertuples(index=False)
    ]
    train_range = (
        f"{split.train['created_at'].min().date()} to "
        f"{split.train['created_at'].max().date()}"
    )
    validation_range = (
        f"{split.validation['created_at'].min().date()} to "
        f"{split.validation['created_at'].max().date()}"
    )
    test_range = (
        f"{split.test['created_at'].min().date()} to "
        f"{split.test['created_at'].max().date()}"
    )
    class_counts = ", ".join(
        f"{label}: {audit_values[f'class_count_{label.casefold()}']}"
        for label in ("Account", "Billing", "Product", "Shipping", "Technical")
    )

    return f"""# Day 08 Workflow Report — Ticket Category Prediction

## Problem specification

At ticket intake, predict one of five canonical categories for one newly created
ticket so that it can be routed promptly. The target is `category`; the primary
metric is macro-F1 because each category should count equally despite modest
class-count differences. Balanced accuracy is reported as a secondary metric.
The model is not used to make customer-impacting decisions without human review.

## Audit and preparation

- Read {raw_rows} CSV rows; retained {audit_values['retained_rows']} after curation.
- Removed blank IDs: {audit_values['blank_ticket_id_rows']}; later repeated ticket IDs:
  {audit_values['duplicate_ticket_id_rows_removed']}.
- Missing targets: {audit_values['missing_target_rows']}; unrecognized targets:
  {audit_values['unrecognized_target_rows']}; `tech` aliases normalized:
  {audit_values['tech_alias_rows_normalized']}.
- Invalid `created_at` values: {audit_values['invalid_created_at_rows']}.
- Exact duplicate rows: {audit_values['exact_duplicate_rows']}.
- Retained class counts: {class_counts}.
- Repeated-description rows retained across the dataset: {audit_values['repeated_description_rows']}
  ({audit_values['unique_description_count']} unique descriptions).

Blank and unsupported targets are not imputed. Repeated ticket IDs are reduced to
their first occurrence before splitting. Missing descriptions are retained as
empty text; categorical text is stripped and normalized without learning
statistics from later periods.

## Split strategy and results

Fixed chronological windows model deployment on future tickets: train ends
before 2025-08-01, validation spans 2025-08-01 through 2025-09-30, and the final
test starts 2025-10-01. The windows are reproducible and preserve temporal order.
The three splits contain {len(split.train)}, {len(split.validation)}, and
{len(split.test)} rows, respectively.

| Split | Date range | Rows |
|---|---|---:|
| Train | {train_range} | {len(split.train)} |
| Validation | {validation_range} | {len(split.validation)} |
| Test | {test_range} | {len(split.test)} |

`TfidfVectorizer` and `OneHotEncoder` are inside a scikit-learn `Pipeline` and
are fitted only on training rows. The final test period is not used to choose
features or tune model settings. The most-frequent dummy classifier is the
reference baseline.

| Model | Split | Rows | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|
{chr(10).join(metric_lines)}

## Leakage controls and limitations

- Available-at-intake features only: `description`, `channel`, and `priority`.
- Excluded identifiers (`ticket_id`, `customer_id`) to prevent memorization.
- Excluded `assigned_team` because it is a routing outcome and a direct category
  proxy in this synthetic generator.
- Excluded `updated_at`, response/resolution times, `customer_rating`,
  `reopen_count`, and `status` because they may be known only after intake.
- Duplicate ticket IDs are removed before the time split, so an ID cannot cross
  partitions.
- Repeated descriptions do cross time windows. They are valid intake text, but
  this generated dataset reuses a small set of category-specific templates;
  consequently, scores can substantially overstate performance on real,
  previously unseen customer language. Treat this as a workflow demonstration,
  not evidence of production readiness.
- The fixed date boundaries depend on this 2025 dataset. A new data window
  requires reviewing class coverage and selecting new cutoffs before evaluation.
"""


def write_outputs(
    source_path: Path,
    output_dir: Path,
    audit: pd.DataFrame,
    metrics: pd.DataFrame,
    report: str,
) -> dict[str, Path]:
    """Validate all destinations before writing any generated evidence."""
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    ensure_outputs_do_not_overwrite_source(source_path, paths.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(paths["data_audit.csv"], index=False)
    metrics.to_csv(paths["split_metrics.csv"], index=False, float_format="%.6f")
    paths["workflow_report.md"].write_text(report, encoding="utf-8")
    return paths
