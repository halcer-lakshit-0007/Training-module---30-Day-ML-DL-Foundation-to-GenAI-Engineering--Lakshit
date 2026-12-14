"""Command-line entry point for Day 09 baseline comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ticket_ml.data import DataQualityError
from ticket_ml.analysis import run_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT.parent
    / "Day-01-Python-Engineering-Ticket-Data-Pipeline"
    / "data"
    / "tickets_synthetic.csv"
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and compare ticket-category baseline models."
    )
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)
    try:
        result = run_experiment(args.input, args.output_dir)
    except (DataQualityError, OSError) as exc:
        parser.exit(2, f"ticket-ml: error: {exc}\n")

    print(
        f"Read {result.raw_rows}; retained {result.valid_rows}; "
        f"splits={result.split_sizes}"
    )
    macro = result.metrics[result.metrics["class"].eq("__macro__")]
    for row in macro.itertuples(index=False):
        balanced = getattr(row, "balanced_accuracy", "n/a")
        print(
            f"{row.model} {row.split}: macro-F1={row.f1:.3f}, "
            f"precision={row.precision:.3f}, recall={row.recall:.3f}"
            + (f", balanced accuracy={balanced:.3f}" if isinstance(balanced, float) else "")
        )
    print(f"Report: {result.output_paths['experiment_report.md']}")
    return 0
