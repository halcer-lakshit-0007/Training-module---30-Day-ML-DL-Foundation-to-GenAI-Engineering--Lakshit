"""Orchestrate the Day 09 baseline experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ticket_ml.data import prepare_dataset, split_chronologically
from ticket_ml.modeling import evaluate_models
from ticket_ml.reporting import build_report, write_outputs


@dataclass(frozen=True)
class ExperimentRun:
    raw_rows: int
    valid_rows: int
    split_sizes: dict[str, int]
    metrics: pd.DataFrame
    output_paths: dict[str, Path]


def run_experiment(source_path: Path, output_dir: Path) -> ExperimentRun:
    prepared = prepare_dataset(source_path)
    split = split_chronologically(prepared.frame)
    evidence = evaluate_models(split)
    report = build_report(prepared.raw_rows, prepared.audit, split, evidence)
    paths = write_outputs(
        source_path,
        output_dir,
        prepared.audit,
        evidence,
        report,
    )
    return ExperimentRun(
        raw_rows=prepared.raw_rows,
        valid_rows=len(prepared.frame),
        split_sizes={
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        metrics=evidence.metrics,
        output_paths=paths,
    )


run_workflow = run_experiment
