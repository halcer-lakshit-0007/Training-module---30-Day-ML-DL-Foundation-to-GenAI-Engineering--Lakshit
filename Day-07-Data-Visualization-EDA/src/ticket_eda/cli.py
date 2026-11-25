"""Command-line entry point for ticket EDA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ticket_wrangling.errors import DataQualityError

from ticket_eda.analysis import run_eda

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT.parent
    / "Day-06-Pandas-Data-Wrangling"
    / "data"
    / "raw"
    / "tickets.csv"
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile, visualize and report on the validated ticket dataset."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help="source ticket CSV (default: Day 06 data/raw/tickets.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="directory for profile tables, figures and report (default: reports/)",
    )
    args = parser.parse_args(argv)

    try:
        result = run_eda(args.input, args.output_dir)
    except DataQualityError as exc:
        parser.exit(2, f"ticket-eda: error: {exc}\n")
    except OSError as exc:
        parser.exit(2, f"ticket-eda: error: cannot write analysis outputs: {exc}\n")

    print(
        f"Read {result.raw_rows} records: {result.valid_rows} valid, "
        f"{result.rejected_rows} rejected."
    )
    print(f"Report: {result.report_path}")
    print(f"Tables: {len(result.table_paths)}; figures: {len(result.figure_paths)}")
    return 0
