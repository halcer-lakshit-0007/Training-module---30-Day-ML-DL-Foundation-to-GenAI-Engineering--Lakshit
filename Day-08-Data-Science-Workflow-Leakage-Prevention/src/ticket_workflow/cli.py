"""Command-line entry point for the leakage-aware ticket workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ticket_wrangling.errors import DataQualityError

from ticket_workflow.analysis import run_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT.parent
    / "Day-01-Python-Engineering-Ticket-Data-Pipeline"
    / "data"
    / "tickets_synthetic.csv"
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit, split, and evaluate a ticket-category prediction workflow."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help="source ticket CSV (default: Day 01 synthetic dataset)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="directory for audit, metrics, and report (default: reports/)",
    )
    args = parser.parse_args(argv)

    try:
        result = run_workflow(args.input, args.output_dir)
    except DataQualityError as exc:
        parser.exit(2, f"ticket-workflow: error: {exc}\n")
    except OSError as exc:
        parser.exit(
            2,
            f"ticket-workflow: error: cannot read/write workflow files: {exc}\n",
        )

    print(
        f"Read {result.raw_rows} records; retained {result.valid_rows}. "
        f"Splits: {result.split_sizes}."
    )
    for row in result.metrics.itertuples(index=False):
        print(
            f"{row.model} {row.split}: macro-F1={row.macro_f1:.3f}, "
            f"balanced accuracy={row.balanced_accuracy:.3f}"
        )
    print(f"Report: {result.output_paths['workflow_report.md']}")
    return 0
