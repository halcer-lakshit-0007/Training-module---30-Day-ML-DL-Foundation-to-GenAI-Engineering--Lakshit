"""Command-line runner for repeated Day 12 ANN training experiments."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from day12_training.workflow import run_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare optimizer and learning-rate settings on the Day 11 ANN."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="directory for curves, metrics, and the experiment report",
    )
    args = parser.parse_args(argv)
    try:
        result = run_workflow(args.output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"day12-training: error: {exc}\n")

    experiment = result["experiment"]
    print(f"Splits: {result['split_sizes']}")
    print("Mean validation results (three seeds each):")
    for row in experiment.aggregate:
        print(
            f"{row['experiment']}: validation BCE="
            f"{row['validation_binary_cross_entropy_mean']:.4f} "
            f"+/- {row['validation_binary_cross_entropy_std']:.4f}, "
            f"malignant recall={row['validation_recall_malignant_mean']:.4f} "
            f"+/- {row['validation_recall_malignant_std']:.4f}"
        )
    test = experiment.final_test_metrics
    print(
        f"Selected by validation: {test['experiment']}; one-time test "
        f"accuracy={test['accuracy']:.4f}, "
        f"malignant recall={test['recall_malignant']:.4f}, "
        f"loss={test['binary_cross_entropy']:.4f}"
    )
    print(f"Report: {result['output_paths']['run_report.md']}")
    return 0
