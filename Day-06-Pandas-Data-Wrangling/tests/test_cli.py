from __future__ import annotations

from pathlib import Path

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
