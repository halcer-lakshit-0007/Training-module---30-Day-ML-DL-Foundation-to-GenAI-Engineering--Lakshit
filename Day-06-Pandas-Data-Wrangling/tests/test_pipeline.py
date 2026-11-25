from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from ticket_wrangling.errors import DataQualityError
from ticket_wrangling.pipeline import read_raw_csv, run_pipeline
from ticket_wrangling.reporting import write_outputs

DAY03_SAMPLE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "tickets.csv"
)
OUTPUT_FILENAMES = (
    "cleaned_tickets.csv",
    "rejected_rows.csv",
    "data_quality.csv",
    "priority_summary.csv",
    "status_summary.csv",
    "category_summary.csv",
    "rating_summary.csv",
)


def _write_single_ticket(path: Path) -> None:
    path.write_text(
        "id,customer,priority,category,status,description,created_at,"
        "resolution_time_hours,customer_rating\n"
        "T1,A,high,billing,closed,desc,2024-01-01,3,4\n",
        encoding="utf-8",
    )


def test_day03_sample_is_cleaned_without_changing_raw_input() -> None:
    raw_before = read_raw_csv(DAY03_SAMPLE)

    result = run_pipeline(DAY03_SAMPLE)

    assert len(result.raw) == 10
    assert len(result.cleaned) == 7
    assert len(result.rejected) == 3
    assert result.cleaned["id"].tolist() == [
        "T001", "T002", "T004", "T005", "T007", "T009", "T010"
    ]
    assert "customer is required" in result.rejected.set_index("ticket_id").loc[
        "T003", "issues"
    ]
    pd.testing.assert_frame_equal(result.raw, raw_before)


def test_csv_header_and_row_shape_are_validated(tmp_path: Path) -> None:
    missing_columns = tmp_path / "missing.csv"
    missing_columns.write_text("id,priority\nT1,high\n", encoding="utf-8")
    with pytest.raises(DataQualityError, match="Missing required column"):
        read_raw_csv(missing_columns)

    extra_field = tmp_path / "extra.csv"
    extra_field.write_text(
        "id,customer,priority,category,status,description,created_at\n"
        "T1,A,high,billing,open,desc,2024-01-01,extra\n",
        encoding="utf-8",
    )
    with pytest.raises(DataQualityError, match="record 1 has 8 fields"):
        read_raw_csv(extra_field)


def test_malformed_csv_fails_loudly(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.csv"
    malformed.write_text(
        'id,customer,priority,category,status,description,created_at\n'
        'T1,A,high,billing,open,"unterminated,2024-01-01\n',
        encoding="utf-8",
    )

    with pytest.raises(DataQualityError, match="malformed"):
        read_raw_csv(malformed)


def test_header_only_and_short_rows_are_handled_explicitly(tmp_path: Path) -> None:
    columns = "id,customer,priority,category,status,description,created_at\n"
    header_only = tmp_path / "header-only.csv"
    header_only.write_text(columns, encoding="utf-8")
    empty_result = run_pipeline(header_only)
    assert empty_result.raw.empty
    assert empty_result.cleaned.empty
    assert empty_result.rejected.empty

    short_row = tmp_path / "short-row.csv"
    short_row.write_text(columns + "T1,A,high,billing,open,description\n", encoding="utf-8")
    short_result = run_pipeline(short_row)
    assert short_result.cleaned.empty
    assert "created_at is required" in short_result.rejected.loc[0, "issues"]


def test_quality_report_exposes_missingness_and_rejections() -> None:
    result = run_pipeline(DAY03_SAMPLE)
    quality = result.quality.set_index("metric")["value"]

    assert quality["rows_read"] == 10
    assert quality["valid_rows"] == 7
    assert quality["rejected_rows"] == 3
    assert quality["raw_missing_resolution_time_hours"] == 4
    assert quality["cleaned_missing_resolution_time_hours"] == 2
    assert quality["cleaned_missing_customer_rating"] == 1
    assert quality["unique_clean_ticket_ids"] == 7


def test_writer_keeps_each_output_separate_and_does_not_write_raw(
    tmp_path: Path,
) -> None:
    result = run_pipeline(DAY03_SAMPLE)
    output_dir = tmp_path / "processed"

    outputs = write_outputs(result, output_dir)

    assert set(outputs) == {
        "cleaned_tickets",
        "rejected_rows",
        "data_quality",
        "priority_summary",
        "status_summary",
        "category_summary",
        "rating_summary",
    }
    assert all(path.is_file() for path in outputs.values())
    assert not (output_dir / "tickets.csv").exists()
    assert len(pd.read_csv(outputs["cleaned_tickets"])) == 7


@pytest.mark.parametrize("filename", OUTPUT_FILENAMES)
def test_writer_rejects_input_path_collision_without_changing_bytes(
    tmp_path: Path, filename: str
) -> None:
    source = tmp_path / filename
    _write_single_ticket(source)
    original_digest = hashlib.sha256(source.read_bytes()).digest()
    result = run_pipeline(source)

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        write_outputs(result, tmp_path)

    assert hashlib.sha256(source.read_bytes()).digest() == original_digest
    assert list(tmp_path.iterdir()) == [source]


def test_writer_rejects_symlink_alias_of_input(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    _write_single_ticket(source)
    output_dir = tmp_path / "processed"
    output_dir.mkdir()
    (output_dir / "cleaned_tickets.csv").symlink_to(source)
    original_digest = hashlib.sha256(source.read_bytes()).digest()
    result = run_pipeline(source)

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        write_outputs(result, output_dir)

    assert hashlib.sha256(source.read_bytes()).digest() == original_digest
