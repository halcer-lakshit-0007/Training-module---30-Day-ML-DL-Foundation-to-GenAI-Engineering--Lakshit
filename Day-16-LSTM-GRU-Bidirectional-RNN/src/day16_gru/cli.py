"""CLI runner for the Day 16 GRU next-token experiment."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .analysis import run_experiment


def main(argv: Optional[Sequence[str]] = None) -> int:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run a NumPy GRU character next-token experiment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "reports",
    )
    args = parser.parse_args(argv)

    result = run_experiment(args.output_dir)
    print(f"Vocabulary size: {result.vocabulary_size}")
    print(f"Split sizes: {result.split_sizes}")
    print(f"Validation perplexity: {result.validation_perplexity:.3f}")
    print(f"Test perplexity: {result.test_perplexity:.3f}")
    print(f"Report: {result.output_paths['experiment_report.md']}")
    return 0
