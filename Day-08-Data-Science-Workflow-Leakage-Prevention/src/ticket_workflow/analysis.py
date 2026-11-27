"""Orchestrate the auditable Day 08 ticket-category workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ticket_workflow.data import prepare_dataset, split_chronologically
from ticket_workflow.modeling import evaluate_models
from ticket_workflow.reporting import build_report, write_outputs


@dataclass(frozen=True)
class WorkflowResult:
    raw_rows: int
    valid_rows: int
    split_sizes: dict[str, int]
    metrics: pd.DataFrame
    output_paths: dict[str, Path]


def run_workflow(source_path: Path, output_dir: Path) -> WorkflowResult:
    """Prepare data, train/evaluate baselines, and persist the report."""
    source_path = Path(source_path)
    output_dir = Path(output_dir)
    prepared = prepare_dataset(source_path)
    split = split_chronologically(prepared.frame)
    metrics = evaluate_models(split)
    report = build_report(prepared.raw_rows, prepared.audit, split, metrics)
    output_paths = write_outputs(
        source_path,
        output_dir,
        prepared.audit,
        metrics,
        report,
    )
    return WorkflowResult(
        raw_rows=prepared.raw_rows,
        valid_rows=len(prepared.frame),
        split_sizes={
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        metrics=metrics,
        output_paths=output_paths,
    )
