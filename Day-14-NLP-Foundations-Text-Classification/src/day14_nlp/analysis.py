"""Run the chronological text experiment and save auditable result artifacts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd

from ticket_ml.data import prepare_dataset, split_chronologically

from day14_nlp.audit import build_text_audits
from day14_nlp.modeling import ExperimentResult, evaluate_text_models
from day14_nlp.reporting import build_report, write_outputs


@dataclass(frozen=True)
class ExperimentRun:
    raw_rows: int
    valid_rows: int
    split_sizes: Dict[str, int]
    metrics: pd.DataFrame
    selected_model: str
    output_paths: Dict[str, Path]


def run_experiment(source_path: Path, output_dir: Path) -> ExperimentRun:
    prepared = prepare_dataset(source_path)
    split = split_chronologically(prepared.frame)
    text_audit, class_distribution, repeated_descriptions = build_text_audits(
        prepared, split
    )
    evidence: ExperimentResult = evaluate_text_models(split)
    report = build_report(
        prepared=prepared,
        split=split,
        text_audit=text_audit,
        class_distribution=class_distribution,
        repeated_descriptions=repeated_descriptions,
        evidence=evidence,
    )
    output_paths = write_outputs(
        source_path=source_path,
        output_dir=output_dir,
        prepared_audit=prepared.audit,
        text_audit=text_audit,
        class_distribution=class_distribution,
        repeated_descriptions=repeated_descriptions,
        evidence=evidence,
        report=report,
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
        selected_model=evidence.selected_model,
        output_paths=output_paths,
    )
