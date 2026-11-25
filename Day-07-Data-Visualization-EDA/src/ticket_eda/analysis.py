"""Orchestration for reproducible ticket profiling, plots and findings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from ticket_wrangling.pipeline import run_pipeline
from ticket_wrangling.reporting import ensure_outputs_do_not_overwrite_source

from ticket_eda.charts import create_charts
from ticket_eda.charts import FIGURE_NAMES
from ticket_eda.profile import DataProfile, build_profile
from ticket_eda.report import build_report


@dataclass(frozen=True)
class EDAResult:
    """Summary of files and row counts produced by one EDA run."""

    raw_rows: int
    valid_rows: int
    rejected_rows: int
    report_path: Path
    table_paths: Dict[str, Path]
    figure_paths: Dict[str, Path]
    profile: DataProfile


def run_eda(input_path: Path, output_dir: Path) -> EDAResult:
    """Reuse Day 06 cleaning, then write profiles, six plots and a findings report."""
    pipeline_result = run_pipeline(input_path)
    frame = pipeline_result.cleaned
    profile = build_profile(frame)
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "column_profile": profile.column_profile,
        "missingness": profile.missingness,
        "numeric_summary": profile.numeric_summary,
        "categorical_counts": profile.categorical_counts,
        "rating_distribution": profile.rating_distribution,
    }
    table_paths: Dict[str, Path] = {}
    for name, table in tables.items():
        table_path = output_dir / f"{name}.csv"
        table_paths[name] = table_path

    report_path = output_dir / "eda_report.md"
    figure_paths = {
        name: output_dir / "figures" / f"{name}.png"
        for name in FIGURE_NAMES
    }
    ensure_outputs_do_not_overwrite_source(
        Path(input_path),
        [*table_paths.values(), report_path, *figure_paths.values()],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(table_paths[name], index=False)
    written_figure_paths = create_charts(frame, profile, output_dir / "figures")
    report_path.write_text(
        build_report(
            raw_rows=len(pipeline_result.raw),
            rejected_rows=len(pipeline_result.rejected),
            frame=frame,
            profile=profile,
        ),
        encoding="utf-8",
    )
    return EDAResult(
        raw_rows=len(pipeline_result.raw),
        valid_rows=len(frame),
        rejected_rows=len(pipeline_result.rejected),
        report_path=report_path,
        table_paths=table_paths,
        figure_paths=written_figure_paths,
        profile=profile,
    )
