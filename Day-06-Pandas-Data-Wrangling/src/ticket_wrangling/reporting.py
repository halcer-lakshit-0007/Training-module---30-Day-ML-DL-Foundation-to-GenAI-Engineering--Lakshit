"""Write each pipeline product to a separate, reproducible output file."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from ticket_wrangling.pipeline import PipelineResult


def write_outputs(result: PipelineResult, output_dir: Path) -> Dict[str, Path]:
    """Write cleaned rows, rejection reasons, quality and analytics CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "cleaned_tickets": result.cleaned,
        "rejected_rows": result.rejected,
        "data_quality": result.quality,
        **{
            f"{name}_summary": frame
            for name, frame in result.summaries.items()
        },
    }
    outputs: Dict[str, Path] = {}
    for name, frame in frames.items():
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False, na_rep="")
        outputs[name] = path
    return outputs
