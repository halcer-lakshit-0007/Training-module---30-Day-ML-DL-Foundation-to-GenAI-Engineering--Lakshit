import numpy as np
import pytest

from day12_training.config import (
    BATCH_SIZE,
    EXPERIMENTS,
    SEEDS,
    training_config,
)
from day12_training.experiments import (
    aggregate_trials,
    classification_metrics,
    evaluate_final_test,
    review_previous_validation_errors,
    select_experiment,
)


def test_experiment_matrix_has_declared_hypotheses_and_one_factor_changes():
    baseline = EXPERIMENTS[0]
    assert baseline.changed_factor == "reference"
    assert len(EXPERIMENTS) == 5
    assert len(SEEDS) == 3
    assert all(experiment.hypothesis for experiment in EXPERIMENTS)

    for experiment in EXPERIMENTS[1:]:
        config = training_config(experiment, seed=42)
        assert config.batch_size == BATCH_SIZE
        if experiment.changed_factor == "optimizer":
            assert experiment.learning_rate == baseline.learning_rate
        else:
            assert experiment.changed_factor == "learning rate"
            assert experiment.optimizer == baseline.optimizer


def test_training_config_applies_optimizer_learning_rate_and_seed():
    experiment = EXPERIMENTS[2]
    config = training_config(experiment, seed=44)

    assert config.optimizer == "adam"
    assert config.learning_rate == 0.03
    assert config.seed == 44
    assert config.batch_size == BATCH_SIZE


def test_aggregate_reports_mean_and_sample_standard_deviation():
    trials = []
    seed_losses = (0.2, 0.4, 0.6)
    for experiment in EXPERIMENTS:
        for seed, loss in zip(SEEDS, seed_losses):
            trials.append(
                {
                    "experiment": experiment.name,
                    "validation_binary_cross_entropy": loss,
                    "validation_accuracy": 0.8,
                    "validation_precision_malignant": 0.8,
                    "validation_recall_malignant": 0.8,
                    "validation_f1_malignant": 0.8,
                    "validation_roc_auc": 0.9,
                    "train_binary_cross_entropy": 0.3,
                    "best_epoch": 10,
                    "runtime_seconds": 1.0,
                    "seed": seed,
                }
            )

    aggregate = aggregate_trials(trials)
    assert aggregate[0]["validation_binary_cross_entropy_mean"] == pytest.approx(0.4)
    assert aggregate[0]["validation_binary_cross_entropy_std"] == pytest.approx(0.2)
    assert aggregate[0]["seed_count"] == 3


def test_selection_uses_validation_loss_not_any_test_result():
    summary = [
        {
            "experiment": "worse_validation",
            "validation_binary_cross_entropy_mean": 0.5,
            "validation_roc_auc_mean": 0.99,
            "test_accuracy": 1.0,
        },
        {
            "experiment": "best_validation",
            "validation_binary_cross_entropy_mean": 0.2,
            "validation_roc_auc_mean": 0.8,
            "test_accuracy": 0.0,
        },
    ]

    assert select_experiment(summary) == "best_validation"
    with pytest.raises(ValueError, match="empty"):
        select_experiment([])


def test_final_test_metrics_predict_once_for_the_selected_model():
    class PredictionSpy:
        calls = 0

        def predict_proba(self, features):
            self.calls += 1
            return np.full(features.shape[0], 0.5)

    labels = np.tile(np.array([0.0, 1.0]), 20)
    features = np.column_stack(
        [np.arange(labels.size, dtype=np.float64), labels * 2.0]
    )
    from ann_fundamentals.config import TrainingConfig
    from ann_fundamentals.data import prepare_data

    splits = prepare_data(
        features, labels, ("row", "signal"), TrainingConfig(seed=42)
    )
    model = PredictionSpy()

    metrics = evaluate_final_test(model, splits)

    assert model.calls == 1
    assert metrics["samples"] == len(splits.test_indices)
    assert metrics["split"] == "test"
    assert metrics["false_negative"] == 0
    assert metrics["false_positive"] > 0


def test_previous_day_validation_errors_are_rechecked_on_same_rows():
    class PredictionSpy:
        calls = 0

        def predict_proba(self, features):
            self.calls += 1
            return np.full(features.shape[0], 0.5)

    from ann_fundamentals.config import TrainingConfig
    from ann_fundamentals.data import load_dataset, prepare_data

    features, labels, feature_names = load_dataset()
    splits = prepare_data(
        features, labels, feature_names, TrainingConfig(seed=42)
    )
    model = PredictionSpy()

    review = review_previous_validation_errors(model, splits)

    assert model.calls == 1
    assert [row["dataset_row"] for row in review] == [40, 363]
    assert [row["actual"] for row in review] == ["malignant", "benign"]
    assert [row["day12_review"] for row in review] == [
        "correct",
        "still misclassified",
    ]


def test_metric_validation_rejects_misaligned_or_nonfinite_probabilities():
    with pytest.raises(ValueError, match="aligned"):
        classification_metrics(np.array([0.0, 1.0]), np.array([0.1]))
    with pytest.raises(ValueError, match="between 0 and 1"):
        classification_metrics(np.array([0.0, 1.0]), np.array([0.1, 1.1]))


def test_metrics_handle_missing_predicted_class():
    metrics = classification_metrics(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.1, 0.2, 0.3, 0.4]),
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision_malignant"] == 0.0
    assert metrics["recall_malignant"] == 0.0
    assert metrics["f1_malignant"] == 0.0
