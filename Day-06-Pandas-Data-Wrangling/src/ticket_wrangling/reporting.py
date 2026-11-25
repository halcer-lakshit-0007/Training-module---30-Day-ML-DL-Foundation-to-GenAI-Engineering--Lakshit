"""Write each pipeline product to a separate, reproducible output file."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Dict

import pandas as pd

from ticket_wrangling.errors import DataQualityError
from ticket_wrangling.pipeline import PipelineResult


def _same_path(path: Path, source: Path) -> bool:
    """Compare normalized paths and existing filesystem aliases."""
    if path.resolve() == source.resolve():
        return True
    try:
        return path.samefile(source)
    except FileNotFoundError:
        return False


def ensure_outputs_do_not_overwrite_source(
    source_path: Path, output_paths: Iterable[Path]
) -> None:
    """Reject output paths that resolve to or alias the source file."""
    source = source_path.resolve()
    for path in output_paths:
        if _same_path(path, source):
            raise DataQualityError(
                f"Refusing to overwrite input CSV '{source}' with generated output "
                f"'{path}'. Choose a different output directory."
            )


def write_outputs(result: PipelineResult, output_dir: Path) -> Dict[str, Path]:
    """Write outputs after ensuring none can replace the source CSV."""
    frames = {
        "cleaned_tickets": result.cleaned,
        "rejected_rows": result.rejected,
        "data_quality": result.quality,
        **{
            f"{name}_summary": frame
            for name, frame in result.summaries.items()
        },
    }
    outputs = {name: output_dir / f"{name}.csv" for name in frames}
    ensure_outputs_do_not_overwrite_source(result.source_path, outputs.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in outputs.items():
        frames[name].to_csv(path, index=False, na_rep="")
    return outputs
