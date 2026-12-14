from pathlib import Path

import pandas as pd
import pytest

from ticket_tuning.data import DataQualityError, load_and_split
from ticket_tuning import experiments
from ticket_tuning.experiments import BASELINE, CANDIDATES, run_experiments
from ticket_tuning.workflow import run_workflow


def test_controlled_experiments_preserve_test_for_final_selection(
    synthetic_tickets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = load_and_split(synthetic_tickets)
    assert [len(split.train), len(split.validation), len(split.test)] == [690, 180, 302]

    original_builder = experiments.build_model
    test_indices = set(split.test.index)
    test_prediction_calls: list[tuple[int, ...]] = []

    class ObservedModel:
        def __init__(self, candidate):
            self.model = original_builder(candidate)

        def fit(self, features, labels):
            self.model.fit(features, labels)
            return self

        def predict(self, features):
            if set(features.index) == test_indices:
                test_prediction_calls.append(tuple(features.index))
            return self.model.predict(features)

    monkeypatch.setattr(
        experiments, "build_model", lambda candidate: ObservedModel(candidate)
    )
    result = run_experiments(split)
    assert len(test_prediction_calls) == 1
    table = result.experiment_table
    assert table["model"].tolist() == [candidate.name for candidate in CANDIDATES]
    assert table["validation_macro_f1"].notna().all()
    selected_validation_score = table.loc[
        table["model"].eq(result.selected_candidate.name), "validation_macro_f1"
    ].iloc[0]
    assert selected_validation_score == table["validation_macro_f1"].max()
    assert result.final_test_metrics["model"].unique().tolist() == [
        result.selected_candidate.name
    ]
    assert set(result.validation_per_class["split"]) == {"validation"}
    assert len(result.final_test_confusion) == 25
    assert set(result.final_test_misclassified.columns) == {
        "ticket_id", "created_at", "actual", "predicted",
        "description", "channel", "priority",
    }


def test_candidate_changes_are_isolated_one_factor_at_a_time() -> None:
    for candidate in CANDIDATES[1:]:
        differences = [
            field
            for field in ("class_weight", "c_value", "ngram_range")
            if getattr(candidate, field) != getattr(BASELINE, field)
        ]
        assert len(differences) == 1
        assert candidate.changed_factor != "reference"


def test_test_labels_do_not_change_validation_model_selection(
    synthetic_tickets: Path,
) -> None:
    split = load_and_split(synthetic_tickets)
    original = run_experiments(split)
    altered_test = split.test.copy()
    labels = altered_test["category"].tolist()
    altered_test["category"] = labels[1:] + labels[:1]
    changed = run_experiments(
        type(split)(split.train, split.validation, altered_test)
    )
    assert changed.selected_candidate == original.selected_candidate
    pd.testing.assert_frame_equal(
        changed.experiment_table,
        original.experiment_table,
    )


def test_workflow_writes_experiment_evidence(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    run = run_workflow(synthetic_tickets, tmp_path / "reports")
    report_path = run.output_paths["performance_report.md"]
    report = report_path.read_text(encoding="utf-8")
    normalized = " ".join(report.split()).lower()
    assert "selected only from validation evidence" in normalized
    assert "evaluated once on the held-out test period" in normalized
    assert "trade-off" in normalized
    for name in (
        "experiment_table.csv",
        "validation_per_class.csv",
        "final_test_metrics.csv",
        "final_test_confusion.csv",
        "final_test_misclassified.csv",
    ):
        assert (tmp_path / "reports" / name).is_file()
    experiments = pd.read_csv(tmp_path / "reports" / "experiment_table.csv")
    assert len(experiments) == len(CANDIDATES)


def test_missing_and_empty_input_fail_explicitly(tmp_path: Path) -> None:
    with pytest.raises(DataQualityError, match="does not exist"):
        load_and_split(tmp_path / "missing.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataQualityError, match="Unable to read"):
        load_and_split(empty)


def test_output_alias_is_rejected_without_overwriting_source(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    source_alias = output_dir / "experiment_table.csv"
    source_alias.write_bytes(synthetic_tickets.read_bytes())
    original = source_alias.read_bytes()
    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        run_workflow(source_alias, output_dir)
    assert source_alias.read_bytes() == original
