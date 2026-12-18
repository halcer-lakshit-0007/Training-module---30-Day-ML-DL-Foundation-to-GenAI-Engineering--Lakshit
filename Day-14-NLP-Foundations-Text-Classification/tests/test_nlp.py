from pathlib import Path

import pandas as pd
import pytest

from ticket_ml.data import DataQualityError, prepare_dataset, split_chronologically

from day14_nlp.analysis import run_experiment
from day14_nlp.audit import build_text_audits
from day14_nlp.config import MODEL_SPECS, build_vectorizer
from day14_nlp.modeling import _select_model, build_text_pipeline

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_TICKETS = (
    REPOSITORY_ROOT
    / "Day-01-Python-Engineering-Ticket-Data-Pipeline"
    / "data"
    / "tickets_synthetic.csv"
)


def test_text_pipeline_fits_vocabulary_on_training_text_only():
    training = pd.Series(
        ["refund invoice", "crash login", "refund payment", "server crash"]
    )
    labels = pd.Series(["Billing", "Technical", "Billing", "Technical"])
    validation = ["validationonlytoken"]

    model = build_text_pipeline(MODEL_SPECS[2]).fit(training, labels)
    vectorizer = model.named_steps["vectorizer"]
    transformed = vectorizer.transform(validation)

    assert "refund" in vectorizer.vocabulary_
    assert "validationonlytoken" not in vectorizer.vocabulary_
    assert transformed.shape[0] == 1
    assert transformed.nnz == 0


def test_vectorizers_keep_negation_and_make_expected_ngram_features():
    text = "refund did not arrive"
    unigram = build_vectorizer(MODEL_SPECS[2]).fit([text])
    bigram = build_vectorizer(MODEL_SPECS[3]).fit([text])

    assert unigram.stop_words is None
    assert "not" in unigram.vocabulary_
    assert "did not" not in unigram.vocabulary_
    assert "did not" in bigram.vocabulary_
    assert "not arrive" in bigram.vocabulary_


def test_model_selection_uses_validation_tie_breaks_in_documented_order():
    tied = pd.DataFrame(
        [
            {"model": "zeta", "f1": 0.9, "balanced_accuracy": 0.9},
            {"model": "alpha", "f1": 0.9, "balanced_accuracy": 0.9},
            {"model": "balanced", "f1": 0.9, "balanced_accuracy": 0.95},
        ]
    )
    assert _select_model(tied) == "balanced"
    assert _select_model(tied.iloc[:2]) == "alpha"


def test_text_audit_finds_blank_repeated_and_conflicting_descriptions():
    prepared = prepare_dataset(SYNTHETIC_TICKETS)
    split = split_chronologically(prepared.frame)
    audit, class_distribution, repeated = build_text_audits(prepared, split)

    all_rows = audit.loc[audit["scope"].eq("all_curated")].iloc[0]
    assert all_rows["blank_description_rows"] > 0
    assert all_rows["repeated_description_templates"] > 0
    assert all_rows["conflicting_label_templates"] > 0
    assert set(class_distribution["scope"]) == {"train", "validation", "test"}
    assert repeated["conflicting_labels"].any()


def test_end_to_end_evaluates_only_validation_candidates_and_one_test_model(
    tmp_path: Path,
):
    run = run_experiment(SYNTHETIC_TICKETS, tmp_path / "reports")

    assert run.split_sizes == {"train": 690, "validation": 180, "test": 302}
    assert run.raw_rows == 1212
    assert run.valid_rows == 1172
    metrics = pd.read_csv(run.output_paths["model_metrics.csv"])
    validation_models = set(
        metrics.loc[metrics["split"].eq("validation"), "model"]
    )
    test_models = set(metrics.loc[metrics["split"].eq("test"), "model"])
    assert validation_models == {spec.name for spec in MODEL_SPECS}
    assert test_models == {run.selected_model}
    assert len(pd.read_csv(run.output_paths["cross_validation.csv"])) == 4
    assert set(pd.read_csv(run.output_paths["cross_validation.csv"])["folds"]) == {5}
    assert (tmp_path / "reports" / "repeated_descriptions.csv").exists()
    assert (tmp_path / "reports" / "feature_examples.csv").exists()
    report = run.output_paths["experiment_report.md"].read_text(encoding="utf-8")
    normalized = " ".join(report.split()).lower()
    assert "vocabulary and idf weights are learned only" in normalized
    assert "misclassified examples" in normalized
    assert "conflicting-label examples" in normalized
    assert "not used to modify labels" in normalized


def test_experiment_refuses_to_overwrite_its_input_csv(tmp_path: Path):
    source = tmp_path / "model_metrics.csv"
    source.write_bytes(SYNTHETIC_TICKETS.read_bytes())
    original = source.read_bytes()

    with pytest.raises(DataQualityError, match="Refusing to overwrite input CSV"):
        run_experiment(source, tmp_path)

    assert source.read_bytes() == original
