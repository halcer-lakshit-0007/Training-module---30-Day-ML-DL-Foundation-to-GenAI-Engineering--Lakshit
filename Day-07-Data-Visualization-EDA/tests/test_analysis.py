from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from ticket_eda.analysis import run_eda
from ticket_eda.charts import create_charts
from ticket_eda.profile import build_profile
from ticket_eda.report import build_report
from ticket_wrangling.errors import DataQualityError

DAY06_RAW = (
    Path(__file__).resolve().parents[2]
    / "Day-06-Pandas-Data-Wrangling"
    / "data"
    / "raw"
    / "tickets.csv"
)
EDA_OUTPUTS = (
    "column_profile.csv",
    "missingness.csv",
    "numeric_summary.csv",
    "categorical_counts.csv",
    "rating_distribution.csv",
    "eda_report.md",
    "figures/category_counts.png",
    "figures/resolution_distribution.png",
    "figures/rating_distribution.png",
    "figures/resolution_by_category.png",
    "figures/hours_vs_rating.png",
    "figures/missingness.png",
)


def _write_ticket_csv(path: Path, rows: list[str]) -> None:
    path.write_text(
        "id,customer,priority,category,status,description,created_at,"
        "resolution_time_hours,customer_rating\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )


def test_six_labeled_charts_are_written(ticket_frame: pd.DataFrame, tmp_path: Path) -> None:
    profile = build_profile(ticket_frame)

    figures = create_charts(ticket_frame, profile, tmp_path / "figures")

    assert set(figures) == {
        "category_counts",
        "resolution_distribution",
        "rating_distribution",
        "resolution_by_category",
        "hours_vs_rating",
        "missingness",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures.values())


def test_report_supports_findings_and_avoids_causal_claims(
    ticket_frame: pd.DataFrame,
) -> None:
    profile = build_profile(ticket_frame)
    report = build_report(
        raw_rows=7,
        rejected_rows=2,
        frame=ticket_frame,
        profile=profile,
    )

    assert "Pearson r =" in report
    assert "does not establish why values are missing" in report
    assert "cannot show that one field causes another" in report
    assert "1 resolution-time outlier(s)" in report
    assert "figures/category_counts.png" in report


def test_empty_report_does_not_invent_a_top_category(ticket_frame: pd.DataFrame) -> None:
    empty = ticket_frame.iloc[0:0].copy()
    report = build_report(
        raw_rows=0,
        rejected_rows=0,
        frame=empty,
        profile=build_profile(empty),
    )

    assert "`none` is the most frequent category with 0 of 0 valid tickets" in report
    assert "Pearson correlation is not reported" in report


def test_full_analysis_reuses_day06_validation_and_writes_report(
    tmp_path: Path,
) -> None:
    result = run_eda(DAY06_RAW, tmp_path / "reports")

    assert (result.raw_rows, result.valid_rows, result.rejected_rows) == (10, 7, 3)
    assert result.report_path.is_file()
    assert len(result.table_paths) == 5
    assert len(result.figure_paths) == 6
    assert "n=5" in result.report_path.read_text(encoding="utf-8")
    assert pd.read_csv(result.table_paths["column_profile"]).shape[0] == 9


def test_extreme_numeric_tokens_are_rejected_by_reused_day06_pipeline(
    tmp_path: Path,
) -> None:
    source = tmp_path / "numeric_edges.csv"
    _write_ticket_csv(
        source,
        [
            "T1,A,high,billing,closed,valid,2024-01-01,3,4",
            f"T2,B,low,technical,closed,huge rating,2024-01-02,,{'9' * 1000}",
            "T3,C,medium,account,closed,overflow hours,2024-01-03,1e400,3",
        ],
    )

    result = run_eda(source, tmp_path / "reports")

    assert (result.raw_rows, result.valid_rows, result.rejected_rows) == (3, 1, 2)
    stats = result.profile.numeric_summary.set_index("column")
    assert stats.loc["resolution_time_hours", "count"] == 1
    assert stats.loc["customer_rating", "count"] == 1


@pytest.mark.parametrize("relative_output", EDA_OUTPUTS)
def test_eda_rejects_all_input_output_collisions_before_writing(
    tmp_path: Path, relative_output: str
) -> None:
    output_dir = tmp_path / "reports"
    source = output_dir / relative_output
    source.parent.mkdir(parents=True, exist_ok=True)
    _write_ticket_csv(
        source,
        ["T1,A,high,billing,closed,valid,2024-01-01,3,4"],
    )
    original_digest = hashlib.sha256(source.read_bytes()).digest()

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        run_eda(source, output_dir)

    assert hashlib.sha256(source.read_bytes()).digest() == original_digest
    assert [path for path in output_dir.rglob("*") if path.is_file()] == [source]


def test_eda_rejects_symlink_alias_of_input(tmp_path: Path) -> None:
    source = tmp_path / "tickets.csv"
    _write_ticket_csv(source, ["T1,A,high,billing,closed,valid,2024-01-01,3,4"])
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    (output_dir / "numeric_summary.csv").symlink_to(source)
    original_digest = hashlib.sha256(source.read_bytes()).digest()

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        run_eda(source, output_dir)

    assert hashlib.sha256(source.read_bytes()).digest() == original_digest


def test_cli_runs_reproducibly_to_requested_directory(tmp_path: Path, capsys) -> None:
    from ticket_eda.cli import main

    output = tmp_path / "eda"
    status = main([str(DAY06_RAW), "--output-dir", str(output)])

    assert status == 0
    assert "Read 10 records: 7 valid, 3 rejected." in capsys.readouterr().out
    assert (output / "eda_report.md").exists()
    assert len(list((output / "figures").glob("*.png"))) == 6


def test_cli_exits_nonzero_and_preserves_input_on_output_collision(
    tmp_path: Path, capsys
) -> None:
    from ticket_eda.cli import main

    input_path = tmp_path / "numeric_summary.csv"
    _write_ticket_csv(
        input_path,
        ["T1,A,high,billing,closed,valid,2024-01-01,3,4"],
    )
    original_digest = hashlib.sha256(input_path.read_bytes()).digest()

    with pytest.raises(SystemExit) as exc_info:
        main([str(input_path), "--output-dir", str(tmp_path)])

    assert exc_info.value.code == 2
    assert "Refusing to overwrite input CSV" in capsys.readouterr().err
    assert hashlib.sha256(input_path.read_bytes()).digest() == original_digest
