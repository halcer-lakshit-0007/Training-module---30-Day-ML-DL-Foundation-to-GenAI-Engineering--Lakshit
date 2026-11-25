from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ticket_wrangling.cli import main


def test_cli_runs_pipeline_and_writes_processed_outputs(
    tmp_path: Path, capsys
) -> None:
    project = Path(__file__).resolve().parents[1]
    input_path = project / "data" / "raw" / "tickets.csv"
    output_dir = tmp_path / "result"

    status = main([str(input_path), "--output-dir", str(output_dir)])

    captured = capsys.readouterr()
    assert status == 0
    assert "Read 10 records: 7 valid, 3 rejected." in captured.out
    assert (output_dir / "cleaned_tickets.csv").exists()
    assert (output_dir / "rating_summary.csv").exists()


def test_cli_exits_nonzero_on_input_output_collision(
    tmp_path: Path, capsys
) -> None:
    input_path = tmp_path / "cleaned_tickets.csv"
    input_path.write_text(
        "id,customer,priority,category,status,description,created_at,"
        "resolution_time_hours,customer_rating\n"
        "T1,A,high,billing,closed,desc,2024-01-01,3,4\n",
        encoding="utf-8",
    )
    original_digest = hashlib.sha256(input_path.read_bytes()).digest()

    with pytest.raises(SystemExit) as exc_info:
        main([str(input_path), "--output-dir", str(tmp_path)])

    assert exc_info.value.code == 2
    assert "Refusing to overwrite input CSV" in capsys.readouterr().err
    assert hashlib.sha256(input_path.read_bytes()).digest() == original_digest
