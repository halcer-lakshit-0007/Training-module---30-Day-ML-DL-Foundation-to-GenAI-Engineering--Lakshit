from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from ticket_wrangling.errors import DataQualityError

from ticket_workflow.analysis import run_workflow
from ticket_workflow.data import (
    FEATURE_COLUMNS,
    PreparedDataset,
    prepare_dataset,
    split_chronologically,
)
from ticket_workflow.modeling import build_classifier, model_features
from ticket_workflow.reporting import build_report


def test_real_dataset_audit_normalizes_alias_and_removes_duplicate_ids(
    synthetic_tickets: Path,
) -> None:
    prepared = prepare_dataset(synthetic_tickets)
    audit = prepared.audit.set_index("check")["value"]

    assert prepared.raw_rows == 1212
    assert audit["retained_rows"] == 1172
    assert audit["blank_ticket_id_rows"] == 3
    assert audit["duplicate_ticket_id_rows_removed"] == 12
    assert audit["missing_target_rows"] == 23
    assert audit["tech_alias_rows_normalized"] == 6
    assert audit["invalid_created_at_rows"] == 4
    assert prepared.frame["ticket_id"].is_unique
    assert set(prepared.frame["category"]) == {
        "Account",
        "Billing",
        "Product",
        "Shipping",
        "Technical",
    }


def test_chronological_split_is_disjoint_ordered_and_reproducible(
    synthetic_tickets: Path,
) -> None:
    prepared = prepare_dataset(synthetic_tickets)
    first = split_chronologically(prepared.frame)
    second = split_chronologically(prepared.frame)

    assert [len(first.train), len(first.validation), len(first.test)] == [690, 180, 302]
    assert first.train["created_at"].max() < pd.Timestamp("2025-08-01")
    assert first.validation["created_at"].min() >= pd.Timestamp("2025-08-01")
    assert first.validation["created_at"].max() < pd.Timestamp("2025-10-01")
    assert first.test["created_at"].min() >= pd.Timestamp("2025-10-01")
    for left, right in (
        (first.train, first.validation),
        (first.train, first.test),
        (first.validation, first.test),
    ):
        assert set(left["ticket_id"]).isdisjoint(right["ticket_id"])
    pd.testing.assert_frame_equal(first.test, second.test)


def test_features_exclude_identifiers_target_and_post_outcome_fields() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1"],
            "customer_id": ["C1"],
            "category": ["Billing"],
            "description": ["refund requested"],
            "channel": ["Email"],
            "priority": ["High"],
            "assigned_team": ["Payments"],
            "updated_at": ["2025-01-02"],
            "resolution_time_hours": ["1.0"],
            "customer_rating": ["5"],
            "reopen_count": ["0"],
            "status": ["Resolved"],
        }
    )

    assert tuple(model_features(frame).columns) == FEATURE_COLUMNS


def test_text_vocabulary_is_learned_from_training_rows_only() -> None:
    train = pd.DataFrame(
        {
            "description": ["trainbillingword refund", "traintechnicalword crash"],
            "channel": ["Email", "Chat"],
            "priority": ["High", "Low"],
        }
    )
    validation = pd.DataFrame(
        {
            "description": ["validationonlyword", ""],
            "channel": ["Social", "Carrier"],
            "priority": ["Critical", "Low"],
        }
    )
    labels = pd.Series(["Billing", "Technical"])
    model = build_classifier().fit(train, labels)
    vectorizer = model.named_steps["preprocess"].named_transformers_["description"]
    encoder = model.named_steps["preprocess"].named_transformers_["categorical"]

    assert "trainbillingword" in vectorizer.vocabulary_
    assert validation.loc[0, "description"] not in vectorizer.vocabulary_
    assert "Social" not in encoder.categories_[0]
    assert len(model.predict(validation)) == 2


def test_workflow_writes_scores_and_leakage_report(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    result = run_workflow(synthetic_tickets, tmp_path / "reports")
    metrics_path = result.output_paths["split_metrics.csv"]
    report = result.output_paths["workflow_report.md"].read_text(encoding="utf-8")
    metrics = pd.read_csv(metrics_path)

    assert len(metrics) == 4
    assert set(metrics["model"]) == {
        "most_frequent_baseline",
        "tfidf_logistic_regression",
    }
    assert set(metrics["split"]) == {"validation", "test"}
    assert "assigned_team" in report
    assert "Repeated descriptions do cross time windows" in report
    assert "macro-F1" in report
    assert result.split_sizes == {"train": 690, "validation": 180, "test": 302}


@pytest.mark.parametrize(
    "output_name",
    ("data_audit.csv", "split_metrics.csv", "workflow_report.md"),
)
def test_all_output_collisions_preserve_source_before_writing(
    synthetic_tickets: Path, tmp_path: Path, output_name: str
) -> None:
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    source_copy = output_dir / output_name
    source_copy.write_bytes(synthetic_tickets.read_bytes())
    original_digest = hashlib.sha256(source_copy.read_bytes()).digest()

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        run_workflow(source_copy, output_dir)

    assert hashlib.sha256(source_copy.read_bytes()).digest() == original_digest
    assert list(output_dir.iterdir()) == [source_copy]


def test_symlink_output_alias_preserves_source(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    alias = output_dir / "data_audit.csv"
    alias.symlink_to(synthetic_tickets)
    original_digest = hashlib.sha256(synthetic_tickets.read_bytes()).digest()

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        run_workflow(synthetic_tickets, output_dir)

    assert alias.is_symlink()
    assert hashlib.sha256(synthetic_tickets.read_bytes()).digest() == original_digest
    assert list(output_dir.iterdir()) == [alias]


def test_cli_exits_nonzero_and_preserves_input_on_collision(
    tmp_path: Path, capsys
) -> None:
    from ticket_workflow.cli import main

    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    source = output_dir / "workflow_report.md"
    source.write_bytes(
        (
            Path(__file__).resolve().parents[2]
            / "Day-01-Python-Engineering-Ticket-Data-Pipeline"
            / "data"
            / "tickets_synthetic.csv"
        ).read_bytes()
    )
    original_digest = hashlib.sha256(source.read_bytes()).digest()

    with pytest.raises(SystemExit) as exc_info:
        main([str(source), "--output-dir", str(output_dir)])

    assert exc_info.value.code == 2
    assert "Refusing to overwrite input CSV" in capsys.readouterr().err
    assert hashlib.sha256(source.read_bytes()).digest() == original_digest
    assert list(output_dir.iterdir()) == [source]


def test_missing_required_columns_are_reported(tmp_path: Path) -> None:
    source = tmp_path / "incomplete.csv"
    pd.DataFrame({"ticket_id": ["T1"]}).to_csv(source, index=False)

    with pytest.raises(DataQualityError, match="missing required columns"):
        prepare_dataset(source)


def test_unusable_labels_and_dates_fail_explicitly(tmp_path: Path) -> None:
    source = tmp_path / "unusable.csv"
    pd.DataFrame(
        [
            {
                "ticket_id": "T1",
                "category": "unsupported",
                "created_at": "2025-01-01",
                "description": "one",
                "channel": "Email",
                "priority": "High",
            },
            {
                "ticket_id": "T2",
                "category": "Billing",
                "created_at": "not-a-date",
                "description": "two",
                "channel": "Chat",
                "priority": "Low",
            },
        ]
    ).to_csv(source, index=False)

    with pytest.raises(DataQualityError, match="No rows remain"):
        prepare_dataset(source)


def test_chronological_split_rejects_missing_class_in_test_period(
    synthetic_tickets: Path,
) -> None:
    frame = prepare_dataset(synthetic_tickets).frame
    altered = frame.copy()
    test_period = altered["created_at"] >= pd.Timestamp("2025-10-01")
    altered.loc[test_period, "category"] = "Billing"

    with pytest.raises(
        DataQualityError,
        match="chronological test split does not contain all five classes",
    ):
        split_chronologically(altered)


def test_report_names_future_only_split_and_primary_metric(
    synthetic_tickets: Path,
) -> None:
    prepared: PreparedDataset = prepare_dataset(synthetic_tickets)
    split = split_chronologically(prepared.frame)
    metrics = pd.DataFrame(
        [
            {
                "model": "most_frequent_baseline",
                "split": "test",
                "rows": len(split.test),
                "macro_f1": 0.1,
                "balanced_accuracy": 0.2,
            }
        ]
    )

    report = build_report(prepared.raw_rows, prepared.audit, split, metrics)
    normalized_report = " ".join(report.split()).lower()

    assert "predict one of five canonical categories" in normalized_report
    assert "one newly created" in normalized_report
    assert "final test period is not used to choose features" in normalized_report
