"""CLI runner for the Day 15 RNN sequence experiment."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .analysis import run_experiment_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run a NumPy RNN parity sequence experiment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "reports",
    )
    args = parser.parse_args(argv)

    result = run_experiment_report(args.output_dir)
    print(f"Split sizes: {result.split_sizes}")
    print(f"Simple RNN test accuracy: {result.rnn_test_accuracy:.3f}")
    print(f"Report: {result.output_paths['experiment_report.md']}")
    return 0
