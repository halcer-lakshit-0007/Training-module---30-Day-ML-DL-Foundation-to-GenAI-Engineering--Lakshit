"""Command-line runner for the Day 11 ANN experiment."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ann_fundamentals.workflow import run_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the reproducible Day 11 NumPy ANN."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="directory for metrics, learning curves, diagnostics, and report",
    )
    args = parser.parse_args(argv)
    try:
        result = run_experiment(args.output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"ann-fundamentals: error: {exc}\n")

    print(
        f"Best validation checkpoint: epoch {result['history'].best_epoch}; "
        f"epochs run: {len(result['history'].epochs)}"
    )
    for row in result["metrics"]:
        print(
            f"{row['split']}: accuracy={row['accuracy']:.4f}, "
            f"malignant recall={row['recall_malignant']:.4f}, "
            f"F1={row['f1_malignant']:.4f}, "
            f"ROC-AUC={row['roc_auc']:.4f}, "
            f"loss={row['binary_cross_entropy']:.4f}"
        )
    print(f"Diagnostics: {args.output_dir / 'validation_diagnostics.csv'}")
    print(f"Report: {args.output_dir / 'run_summary.md'}")
    return 0
