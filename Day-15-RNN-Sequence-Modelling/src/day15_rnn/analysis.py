"""Run the complete Day 15 experiment."""

from pathlib import Path

from .data import make_parity_dataset
from .modeling import run_experiment
from .reporting import RunResult, write_experiment


def run_experiment_report(output_dir: Path) -> RunResult:
    split = make_parity_dataset()
    experiment = run_experiment(split)
    return write_experiment(output_dir, split, experiment)
