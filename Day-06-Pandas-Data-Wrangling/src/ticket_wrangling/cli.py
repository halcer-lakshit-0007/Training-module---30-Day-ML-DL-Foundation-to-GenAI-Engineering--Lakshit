"""Command-line entry point for the Day 06 Pandas pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ticket_wrangling.errors import DataQualityError
from ticket_wrangling.pipeline import run_pipeline
from ticket_wrangling.reporting import write_outputs

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clean and summarize support-ticket CSV data.")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "tickets.csv",
        help="source CSV (default: data/raw/tickets.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="directory for processed CSV outputs (default: data/processed)",
    )
    args = parser.parse_args(argv)

    try:
        result = run_pipeline(args.input)
        outputs = write_outputs(result, args.output_dir)
    except DataQualityError as exc:
        parser.exit(2, f"ticket-wrangling: error: {exc}\n")
    except OSError as exc:
        parser.exit(2, f"ticket-wrangling: error: cannot write outputs: {exc}\n")

    print(
        f"Read {len(result.raw)} records: "
        f"{len(result.cleaned)} valid, {len(result.rejected)} rejected."
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0
