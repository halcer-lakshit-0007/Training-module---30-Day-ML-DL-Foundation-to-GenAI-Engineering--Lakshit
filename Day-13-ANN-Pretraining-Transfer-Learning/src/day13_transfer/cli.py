"""CLI for the local Day 13 transfer-learning exercise."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from day13_transfer.workflow import run_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare frozen-feature transfer, fine-tuning, and scratch ANN training."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="directory for curves, metrics, predictions, and the report",
    )
    args = parser.parse_args(argv)
    try:
        outcome = run_workflow(args.output_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"day13-transfer: error: {exc}\n")

    print("Transfer strategies (mean over three seeds):")
    for row in outcome["result"].summary:
        print(
            f"{row['strategy']}: val BCE="
            f"{row['validation_binary_cross_entropy_mean']:.4f} +/- "
            f"{row['validation_binary_cross_entropy_std']:.4f}, "
            f"test accuracy={row['test_accuracy_mean']:.4f} +/- "
            f"{row['test_accuracy_std']:.4f}, "
            f"test recall(8)={row['test_recall_positive_mean']:.4f} +/- "
            f"{row['test_recall_positive_std']:.4f}"
        )
    print(f"Report: {outcome['output_paths']['run_report.md']}")
    return 0
