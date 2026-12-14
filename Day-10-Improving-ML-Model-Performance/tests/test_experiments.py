from pathlib import Path

import pandas as pd
import pytest

from ticket_tuning.data import (
    CANONICAL_LABELS,
    DataQualityError,
    TemporalSplit,
    load_and_split,
)
from ticket_tuning import experiments
from ticket_tuning.experiments import (
    BASELINE,
    CANDIDATES,
    model_features,
    run_experiments,
)
from ticket_tuning.workflow import run_workflow


def test_controlled_experiments_preserve_test_for_final_selection(
    synthetic_tickets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = load_and_split(synthetic_tickets)
    assert [len(split.train), len(split.validation), len(split.test)] == [690, 180, 302]
    assert split.train["created_at"].max() < pd.Timestamp("2025-08-01")
    assert split.validation["created_at"].min() >= pd.Timestamp("2025-08-01")
    assert split.validation["created_at"].max() < pd.Timestamp("2025-10-01")
    assert split.test["created_at"].min() >= pd.Timestamp("2025-10-01")

    original_builder = experiments.build_model
    test_indices = set(split.test.index)
    test_prediction_calls: list[tuple[int, ...]] = []

    class ObservedModel:
        def __init__(self, candidate):
            self.model = original_builder(candidate)

        def __getattr__(self, name):
            return getattr(self.model, name)

        def fit(self, features, labels):
            self.model.fit(features, labels)
            return self

        def predict_proba(self, features):
            if set(features.index) == test_indices:
                test_prediction_calls.append(tuple(features.index))
            return self.model.predict_proba(features)

    monkeypatch.setattr(
        experiments, "build_model", lambda candidate: ObservedModel(candidate)
    )
    result = run_experiments(split)
    assert len(test_prediction_calls) == 1
    assert result.selected_candidate.name == "weaker_regularization_c10"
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
    assert set(result.final_test_metrics["metric_scope"]) == {
        "class", "macro", "weighted", "micro", "overall"
    }
    assert set(result.validation_per_class["split"]) == {"validation"}
    assert len(result.final_test_confusion) == 25
    assert result.final_test_confusion["count"].sum() == len(split.test)
    assert (
        result.validation_confusion.groupby("model")["count"].sum().eq(
            len(split.validation)
        ).all()
    )
    assert result.final_test_misclassified["actual"].ne(
        result.final_test_misclassified["predicted"]
    ).all()
    assert result.final_test_misclassified["predicted_probability"].between(
        0, 1
    ).all()
    overall = result.final_test_metrics.loc[
        result.final_test_metrics["metric_scope"].eq("overall")
    ].iloc[0]
    assert overall["micro_f1"] == overall["accuracy"]
    assert overall["top_2_accuracy"] >= overall["accuracy"]
    assert overall["log_loss"] > 0
    assert 0 <= overall["multiclass_brier_score"] <= 2
    assert 0 <= overall["macro_roc_auc_ovr"] <= 1
    assert -1 <= overall["matthews_corrcoef"] <= 1
    assert "validation_macro_roc_auc_ovr" in table
    assert {
        "ticket_id", "created_at", "actual", "predicted",
        "description", "channel", "priority",
    } <= set(result.final_test_misclassified.columns)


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
        "data_audit.csv",
        "experiment_table.csv",
        "training_per_class.csv",
        "validation_per_class.csv",
        "validation_confusion.csv",
        "validation_misclassified.csv",
        "final_test_metrics.csv",
        "final_test_confusion.csv",
        "final_test_misclassified.csv",
    ):
        assert (tmp_path / "reports" / name).is_file()
    experiments = pd.read_csv(tmp_path / "reports" / "experiment_table.csv")
    assert len(experiments) == len(CANDIDATES)
    audit = pd.read_csv(tmp_path / "reports" / "data_audit.csv")
    assert {"raw_rows", "retained_rows", "excluded_rows"} <= set(audit["check"])


def test_empty_and_tokenless_text_are_safe() -> None:
    frame = pd.DataFrame({
        "description": ["", "!!!", "A"],
        "channel": ["Email", "Chat", "Phone"],
        "priority": ["Low", "High", "Medium"],
    })
    normalized = model_features(frame)
    assert normalized["description"].tolist() == [
        "missingdescriptiontoken",
        "missingdescriptiontoken",
        "missingdescriptiontoken",
    ]
    with_nonempty = model_features(pd.DataFrame({
        "description": ["", "!!!", "valid description"],
        "channel": ["Email", "Chat", "Phone"],
        "priority": ["Low", "High", "Medium"],
    }))
    assert with_nonempty["description"].tolist() == [
        "",
        "!!!",
        "valid description",
    ]


def test_absent_test_class_reports_undefined_auc_without_failing() -> None:
    records = []
    for split_name, date in (
        ("train", "2025-07-01"),
        ("validation", "2025-08-15"),
        ("test", "2025-10-15"),
    ):
        labels = CANONICAL_LABELS[:-1] if split_name == "test" else CANONICAL_LABELS
        for index, label in enumerate(labels):
            records.append({
                "ticket_id": f"{split_name}-{index}",
                "created_at": pd.Timestamp(date),
                "category": label,
                "description": "!!!",
                "channel": "Email",
                "priority": "High",
            })
    frame = pd.DataFrame(records)
    split = TemporalSplit(
        frame.loc[frame["created_at"] < pd.Timestamp("2025-08-01")].copy(),
        frame.loc[
            (frame["created_at"] >= pd.Timestamp("2025-08-01"))
            & (frame["created_at"] < pd.Timestamp("2025-10-01"))
        ].copy(),
        frame.loc[frame["created_at"] >= pd.Timestamp("2025-10-01")].copy(),
    )
    result = run_experiments(split)
    absent = result.final_test_metrics.loc[
        result.final_test_metrics["class"].eq("Technical")
    ].iloc[0]
    overall = result.final_test_metrics.loc[
        result.final_test_metrics["metric_scope"].eq("overall")
    ].iloc[0]
    assert absent["support"] == 0
    assert pd.isna(absent["roc_auc_ovr"])
    assert overall["accuracy"] >= 0
    assert pd.isna(overall["macro_roc_auc_ovr"])


def test_missing_and_empty_input_fail_explicitly(tmp_path: Path) -> None:
    with pytest.raises(DataQualityError, match="does not exist"):
        load_and_split(tmp_path / "missing.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataQualityError, match="Unable to read"):
        load_and_split(empty)
    malformed = tmp_path / "malformed.csv"
    malformed.write_text('ticket_id,category\n"unterminated,Account', encoding="utf-8")
    with pytest.raises(DataQualityError, match="Unable to read"):
        load_and_split(malformed)


def test_duplicate_invalid_first_row_does_not_discard_valid_ticket(
    tmp_path: Path,
) -> None:
    labels = CANONICAL_LABELS
    rows = []
    for split_name, date in (
        ("train", "2025-07-01"),
        ("validation", "2025-08-15"),
        ("test", "2025-10-15"),
    ):
        for label in labels:
            ticket_id = f"{split_name}-{label}"
            if split_name == "train" and label == "Account":
                rows.append({
                    "ticket_id": ticket_id,
                    "category": "",
                    "created_at": date,
                    "description": "invalid duplicate row",
                    "channel": "Email",
                    "priority": "High",
                })
            rows.append({
                "ticket_id": ticket_id,
                "category": (
                    "tech"
                    if split_name == "train" and label == "Technical"
                    else label
                ),
                "created_at": date,
                "description": f"{label} ticket description",
                "channel": "Email",
                "priority": "High",
            })
    source = tmp_path / "duplicates.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    split = load_and_split(source)
    assert "train-Account" in set(split.train["ticket_id"])
    audit = split.audit.set_index("check")["value"]
    assert audit["missing_target_rows"] == 1
    assert audit["repeated_ticket_id_rows"] == 1
    assert audit["duplicate_valid_records_removed"] == 0
    assert audit["tech_alias_rows_normalized"] == 1


def test_empty_misclassification_result_keeps_output_columns() -> None:
    from ticket_tuning.experiments import _misclassified_rows

    frame = pd.DataFrame(
        [{
            "ticket_id": "T1",
            "created_at": pd.Timestamp("2025-10-01"),
            "category": "Account",
            "description": "account question",
            "channel": "Email",
            "priority": "Low",
        }],
        index=[3],
    )
    actual = pd.Series(["Account"], index=[3])
    probabilities = pd.DataFrame(
        [[0.8, 0.05, 0.05, 0.05, 0.05]],
        columns=CANONICAL_LABELS,
        index=[3],
    ).to_numpy()
    predicted = pd.Series(["Account"], index=[3])
    empty = _misclassified_rows("model", frame, actual, probabilities, predicted)
    assert empty.empty
    assert "predicted_probability" in empty.columns


def test_missing_columns_and_unusable_labels_fail_explicitly(
    tmp_path: Path,
) -> None:
    missing_columns = tmp_path / "missing-columns.csv"
    pd.DataFrame({"ticket_id": ["T1"], "category": ["Account"]}).to_csv(
        missing_columns, index=False
    )
    with pytest.raises(DataQualityError, match="missing required columns"):
        load_and_split(missing_columns)

    unusable = tmp_path / "unusable.csv"
    pd.DataFrame([{
        "ticket_id": "T1",
        "category": "not-a-category",
        "created_at": "2025-01-01",
        "description": "one",
        "channel": "Email",
        "priority": "Low",
    }]).to_csv(unusable, index=False)
    with pytest.raises(DataQualityError, match="No rows remain"):
        load_and_split(unusable)


@pytest.mark.parametrize("missing_period", ["train", "validation", "test"])
def test_missing_or_empty_time_period_fails_before_experiment(
    tmp_path: Path, missing_period: str
) -> None:
    rows = []
    periods = (
        ("train", "2025-07-01"),
        ("validation", "2025-08-15"),
        ("test", "2025-10-15"),
    )
    for period, date in periods:
        if period == "test" and missing_period == "test":
            continue
        labels = (
            CANONICAL_LABELS[:-1]
            if period == missing_period
            else CANONICAL_LABELS
        )
        for index, label in enumerate(labels):
            rows.append({
                "ticket_id": f"{period}-{index}",
                "category": label,
                "created_at": date,
                "description": f"{label} ticket",
                "channel": "Email",
                "priority": "Low",
            })
    source = tmp_path / f"missing-{missing_period}.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    if missing_period == "test":
        expected = "chronological test split is empty"
    else:
        expected = f"chronological {missing_period} split does not contain"
    with pytest.raises(DataQualityError, match=expected):
        load_and_split(source)


def test_two_output_symlinks_to_same_target_are_rejected(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    shared = tmp_path / "shared-output"
    shared.write_text("preserve", encoding="utf-8")
    (output_dir / "data_audit.csv").symlink_to(shared)
    (output_dir / "experiment_table.csv").symlink_to(shared)
    with pytest.raises(DataQualityError, match="same path"):
        run_workflow(synthetic_tickets, output_dir)
    assert shared.read_text(encoding="utf-8") == "preserve"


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
