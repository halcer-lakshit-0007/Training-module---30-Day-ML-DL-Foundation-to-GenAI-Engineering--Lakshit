"""CLI runner for the Day 18 LLM inference experiment."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .analysis import run_experiment


def main(argv: Optional[Sequence[str]] = None) -> int:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Run the Day 18 LLM inference and evaluation experiment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "reports",
    )
    args = parser.parse_args(argv)

    result = run_experiment(args.output_dir)
    print(f"Output paths: {list(result.output_paths.keys())}")
    print(f"Report: {result.output_paths['experiment_report.md']}")
    return 0