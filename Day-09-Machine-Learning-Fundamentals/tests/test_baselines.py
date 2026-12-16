from pathlib import Path

import pandas as pd

from ticket_ml.analysis import run_experiment, run_workflow
from ticket_ml.data import DataQualityError, prepare_dataset, split_chronologically
from ticket_ml.modeling import build_classifier, model_features
from ticket_ml.reporting import build_report


def test_real_split_and_models(synthetic_tickets: Path, tmp_path: Path) -> None:
    prepared = prepare_dataset(synthetic_tickets)
    split = split_chronologically(prepared.frame)
    assert [len(split.train), len(split.validation), len(split.test)] == [690, 180, 302]

    run = run_experiment(synthetic_tickets, tmp_path / "reports")
    metrics = run.metrics
    assert set(metrics["model"]) == {
        "most_frequent_baseline",
        "tfidf_logistic_regression",
    }
    assert set(metrics["split"]) == {"validation", "test"}
    assert (tmp_path / "reports" / "confusion_matrices.csv").exists()
    assert (tmp_path / "reports" / "misclassified_examples.csv").exists()
    assert run.output_paths["experiment_report.md"].exists()
    report = run.output_paths["experiment_report.md"].read_text(encoding="utf-8")
    assert "test split is not used" in report
    assert "tfidf_logistic_regression" in report
    assert "cross-validation" in report.lower()
    normalized = " ".join(report.split()).lower()
    assert "chosen only on validation macro-f1" in normalized
    assert "4 errors out of 302 final-test tickets" in normalized
    assert "3 of 4 errors had blank descriptions" in normalized
    assert "account -> technical: 1" in normalized
    assert "technical -> billing: 2" in normalized
    assert "298 of 298 ticket rows reused a training description" in normalized
    assert "0 unseen" in normalized
    assert (tmp_path / "reports" / "cross_validation.csv").exists()


def test_features_and_training_only_vocabulary() -> None:
    frame = pd.DataFrame({
        "ticket_id": ["T1"],
        "category": ["Billing"],
        "description": ["trainonly refund"],
        "channel": ["Email"],
        "priority": ["High"],
    })
    assert tuple(model_features(frame).columns) == (
        "description", "channel", "priority"
    )

    train = pd.DataFrame({
        "description": ["trainbilling refund", "traintechnical crash"],
        "channel": ["Email", "Chat"],
        "priority": ["High", "Low"],
    })
    validation = pd.DataFrame({
        "description": ["validationonly"],
        "channel": ["Social"],
        "priority": ["Critical"],
    })
    model = build_classifier().fit(train, pd.Series(["Billing", "Technical"]))
    vectorizer = model.named_steps["preprocess"].named_transformers_["description"]
    assert "trainbilling" in vectorizer.vocabulary_
    assert "validationonly" not in vectorizer.vocabulary_


def test_alias_workflow_and_report_holdout_text(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    run = run_workflow(synthetic_tickets, tmp_path / "reports")
    assert run.split_sizes == {"train": 690, "validation": 180, "test": 302}
    report = run.output_paths["experiment_report.md"].read_text(encoding="utf-8")
    normalized = " ".join(report.split()).lower()
    assert "test split is not used" in normalized
    assert "misclassified_examples.csv" in report


def test_missing_columns_fail_explicitly(tmp_path: Path) -> None:
    source = tmp_path / "missing.csv"
    pd.DataFrame({"ticket_id": ["T1"]}).to_csv(source, index=False)
    try:
        prepare_dataset(source)
    except DataQualityError as exc:
        assert "missing required columns" in str(exc)
    else:
        raise AssertionError("Missing columns did not fail")


def test_output_collision_preserves_source(
    synthetic_tickets: Path, tmp_path: Path
) -> None:
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    for output_name in (
        "data_audit.csv",
        "model_metrics.csv",
        "split_metrics.csv",
        "confusion_matrices.csv",
        "misclassified_examples.csv",
        "cross_validation.csv",
        "experiment_report.md",
    ):
        destination = output_dir / output_name
        destination.write_bytes(synthetic_tickets.read_bytes())
        original = destination.read_bytes()
        try:
            run_experiment(destination, output_dir)
        except DataQualityError as exc:
            assert "Refusing to overwrite input CSV" in str(exc)
        else:
            raise AssertionError("Output collision did not fail")
        assert destination.read_bytes() == original
        destination.unlink()


def test_empty_and_malformed_sources_fail_explicitly(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    try:
        prepare_dataset(empty)
    except DataQualityError as exc:
        assert "Unable to read" in str(exc)
    else:
        raise AssertionError("Empty CSV did not fail")

    missing = tmp_path / "missing.csv"
    try:
        prepare_dataset(missing)
    except DataQualityError as exc:
        assert "does not exist" in str(exc)
    else:
        raise AssertionError("Missing CSV did not fail")


def test_unusable_labels_and_missing_split_class(tmp_path: Path) -> None:
    source = tmp_path / "unusable.csv"
    pd.DataFrame([
        {
            "ticket_id": "T1",
            "category": "unsupported",
            "created_at": "2025-01-01",
            "description": "one",
            "channel": "Email",
            "priority": "High",
        }
    ]).to_csv(source, index=False)
    try:
        prepare_dataset(source)
    except DataQualityError as exc:
        assert "No rows remain" in str(exc)
    else:
        raise AssertionError("Unusable source did not fail")

    labels = ("Account", "Billing", "Product", "Shipping", "Technical")
    rows = []
    for period, date in (
        ("train", "2025-07-01"),
        ("validation", "2025-08-15"),
        ("test", "2025-10-15"),
    ):
        for index, label in enumerate(labels):
            rows.append({
                "ticket_id": f"{period}-{index}",
                "created_at": pd.Timestamp(date),
                "category": "Billing" if period == "test" else label,
                "description": "description",
                "channel": "Email",
                "priority": "High",
            })
    frame = pd.DataFrame(rows)
    try:
        split_chronologically(frame)
    except DataQualityError as exc:
        assert "missing" in str(exc).lower() or "does not contain" in str(exc)
    else:
        raise AssertionError("Missing split class did not fail")
