"""Run controlled experiments and persist their evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ticket_tuning.data import load_and_split
from ticket_tuning.experiments import ExperimentResult, run_experiments
from ticket_tuning.reporting import build_report, write_outputs


@dataclass(frozen=True)
class WorkflowResult:
    split_sizes: dict[str, int]
    experiment: ExperimentResult
    output_paths: dict[str, Path]


def run_workflow(source_path: Path, output_dir: Path) -> WorkflowResult:
    split = load_and_split(source_path)
    experiment = run_experiments(split)
    report = build_report(
        experiment,
        len(split.train),
        len(split.validation),
        len(split.test),
        split.audit,
    )
    output_paths = write_outputs(
        source_path, output_dir, experiment, report, split.audit
    )
    return WorkflowResult(
        split_sizes={
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        experiment=experiment,
        output_paths=output_paths,
    )
