import numpy as np
import pytest

from ann_fundamentals.config import TrainingConfig
from ann_fundamentals.data import prepare_data
from ann_fundamentals.model import BinaryMLP
from ann_fundamentals.workflow import (
    _classification_metrics,
    _diagnostic_rows,
    run_experiment,
)


def test_forward_pass_preserves_expected_shapes_and_probability_bounds():
    model = BinaryMLP(input_dim=3, hidden_units=4, seed=7)
    features = np.ones((5, 3), dtype=np.float64)

    hidden_linear, hidden_activation, logits = model._forward(features)
    probabilities = model.predict_proba(features)

    assert model.W1.shape == (3, 4)
    assert model.b1.shape == (4,)
    assert model.W2.shape == (4, 1)
    assert model.b2.shape == (1,)
    assert hidden_linear.shape == (5, 4)
    assert hidden_activation.shape == (5, 4)
    assert logits.shape == (5,)
    assert probabilities.shape == (5,)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))


def test_prediction_rejects_bad_dimensions_and_nonfinite_values():
    model = BinaryMLP(input_dim=2, hidden_units=3, seed=1)

    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict_proba(np.ones((4, 3)))
    with pytest.raises(ValueError, match="finite"):
        model.predict_proba(np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError, match="2D"):
        model.predict_proba(np.ones(2))


def test_loss_is_stable_for_extreme_logits():
    loss = BinaryMLP.binary_cross_entropy(
        labels=np.array([0.0, 1.0]),
        logits=np.array([1000.0, -1000.0]),
    )

    assert np.isfinite(loss)
    assert loss > 900.0


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "adam"])
def test_supported_optimizers_make_finite_deterministic_updates(optimizer):
    features = np.array([[-1.0, 0.5], [0.2, -0.3], [0.8, 1.1], [1.0, -0.8]])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    config = TrainingConfig(
        seed=17,
        hidden_units=4,
        learning_rate=0.01,
        optimizer=optimizer,
        batch_size=2,
        max_epochs=5,
        patience=5,
    )
    models = [BinaryMLP(2, 4, seed=17) for _ in range(2)]

    for model in models:
        model.fit(features, labels, features, labels, config)

    np.testing.assert_array_equal(models[0].W1, models[1].W1)
    np.testing.assert_array_equal(models[0].W2, models[1].W2)
    assert np.isfinite(models[0].predict_proba(features)).all()


def test_training_config_rejects_unknown_optimizer_and_invalid_moments():
    with pytest.raises(ValueError, match="optimizer"):
        TrainingConfig(optimizer="rmsprop")
    with pytest.raises(ValueError, match="beta1"):
        TrainingConfig(beta1=1.0)
    with pytest.raises(ValueError, match="epsilon"):
        TrainingConfig(epsilon=0.0)
    with pytest.raises(ValueError, match="min_delta"):
        TrainingConfig(min_delta=float("nan"))
    with pytest.raises(ValueError, match="train_hidden_layer"):
        TrainingConfig(train_hidden_layer=1)


def test_training_is_reproducible_and_restores_best_validation_checkpoint():
    features = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [-1.0, 0.0],
         [1.0, 0.0], [2.0, 1.0], [1.0, 2.0]],
        dtype=np.float64,
    )
    labels = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    config = TrainingConfig(
        seed=11,
        hidden_units=5,
        learning_rate=0.05,
        batch_size=2,
        max_epochs=100,
        patience=15,
    )

    models = [BinaryMLP(2, 5, seed=11) for _ in range(2)]
    histories = [
        model.fit(features, labels, features, labels, config)
        for model in models
    ]

    for parameter_name in ("W1", "b1", "W2", "b2"):
        first = getattr(models[0], parameter_name)
        second = getattr(models[1], parameter_name)
        np.testing.assert_array_equal(first, second)
        assert np.isfinite(first).all()
    assert histories[0].epochs == histories[1].epochs
    assert histories[0].best_epoch >= 1
    best_validation_loss = min(
        row["validation_loss"] for row in histories[0].epochs
    )
    restored_loss = BinaryMLP.binary_cross_entropy(
        labels, models[0]._forward(features)[2]
    )
    assert restored_loss == pytest.approx(best_validation_loss)


def test_frozen_hidden_layer_does_not_change_during_fit():
    features = np.array([[-1.0, 0.5], [0.2, -0.3], [0.8, 1.1], [1.0, -0.8]])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    model = BinaryMLP(2, 4, seed=17)
    original_hidden = (model.W1.copy(), model.b1.copy())
    original_output = (model.W2.copy(), model.b2.copy())
    config = TrainingConfig(
        seed=17,
        learning_rate=0.01,
        train_hidden_layer=False,
        batch_size=2,
        max_epochs=5,
        patience=5,
    )

    model.fit(features, labels, features, labels, config)

    np.testing.assert_array_equal(model.W1, original_hidden[0])
    np.testing.assert_array_equal(model.b1, original_hidden[1])
    assert not np.array_equal(model.W2, original_output[0])
    assert not np.array_equal(model.b2, original_output[1])


def test_backpropagation_matches_finite_difference_gradients():
    features = np.array(
        [[0.2, -0.4], [0.8, 0.3], [-0.5, 0.9], [1.2, -1.3]],
        dtype=np.float64,
    )
    labels = np.array([0.0, 1.0, 1.0, 0.0])
    model = BinaryMLP(input_dim=2, hidden_units=3, seed=19)
    parameter_names = ("W1", "b1", "W2", "b2")
    initial_parameters = {
        name: getattr(model, name).copy() for name in parameter_names
    }
    numerical_gradients = {
        name: np.zeros_like(value) for name, value in initial_parameters.items()
    }
    epsilon = 1e-5

    def loss():
        return model.binary_cross_entropy(labels, model._forward(features)[2])

    for name in parameter_names:
        parameter = getattr(model, name)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            positive_loss = loss()
            parameter[index] = original - epsilon
            negative_loss = loss()
            parameter[index] = original
            numerical_gradients[name][index] = (
                positive_loss - negative_loss
            ) / (2.0 * epsilon)

    learning_rate = 1e-4
    model.fit(
        features,
        labels,
        features,
        labels,
        TrainingConfig(
            seed=19,
            hidden_units=3,
            learning_rate=learning_rate,
            batch_size=features.shape[0],
            max_epochs=1,
            patience=1,
        ),
    )

    for name in parameter_names:
        observed_gradients = (
            initial_parameters[name] - getattr(model, name)
        ) / learning_rate
        np.testing.assert_allclose(
            observed_gradients,
            numerical_gradients[name],
            atol=2e-5,
            rtol=2e-3,
        )


def test_preprocessing_fits_scaler_on_training_rows_only():
    labels = np.tile(np.array([0.0, 1.0]), 30)
    features = np.column_stack(
        [np.arange(labels.size, dtype=np.float64), labels * 10.0]
    )
    config = TrainingConfig(seed=5)

    splits = prepare_data(features, labels, ("row_number", "label_signal"), config)

    np.testing.assert_allclose(
        splits.scaler.mean_,
        features[splits.train_indices].mean(axis=0),
    )
    assert not np.allclose(splits.scaler.mean_, features.mean(axis=0))
    assert set(splits.train_indices).isdisjoint(splits.validation_indices)
    assert set(splits.train_indices).isdisjoint(splits.test_indices)
    assert set(splits.validation_indices).isdisjoint(splits.test_indices)
    assert splits.X_train.shape[1] == len(splits.feature_names)


def test_data_preparation_rejects_invalid_labels_and_nonfinite_features():
    features = np.arange(24, dtype=np.float64).reshape(12, 2)
    labels = np.tile(np.array([0.0, 1.0]), 6)
    config = TrainingConfig()

    with pytest.raises(ValueError, match="finite"):
        prepare_data(
            np.where(np.indices(features.shape)[0] == 0, np.nan, features),
            labels,
            ("first", "second"),
            config,
        )
    with pytest.raises(ValueError, match="both binary classes"):
        prepare_data(features, np.zeros(12), ("first", "second"), config)
    with pytest.raises(ValueError, match="feature_names"):
        prepare_data(features, labels, ("only-one",), config)


def test_metrics_handle_missing_predicted_class_without_division_errors():
    metrics = _classification_metrics(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.1, 0.2, 0.3, 0.4]),
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision_malignant"] == 0.0
    assert metrics["recall_malignant"] == 0.0
    assert metrics["f1_malignant"] == 0.0
    assert np.isfinite(metrics["binary_cross_entropy"])


def test_diagnostics_return_five_validation_errors_or_representative_rows():
    labels = np.tile(np.array([0.0, 1.0]), 30)
    features = np.column_stack(
        [np.arange(labels.size, dtype=np.float64), labels * 10.0]
    )
    splits = prepare_data(
        features,
        labels,
        ("row_number", "label_signal"),
        TrainingConfig(seed=3),
    )
    model = BinaryMLP(2, 4, seed=3)
    model.W1.fill(0.0)
    model.b1.fill(0.0)
    model.W2.fill(0.0)
    model.b2.fill(0.0)

    diagnostics = _diagnostic_rows(model, splits)

    assert len(diagnostics) == 5
    assert all("is_error" in row for row in diagnostics)
    assert all(0.0 < row["probability_malignant"] < 1.0 for row in diagnostics)


def test_experiment_report_inspects_validation_error_directions(tmp_path):
    run_experiment(tmp_path)
    report = (tmp_path / "run_summary.md").read_text(encoding="utf-8").lower()

    assert "2 errors among 114 examples" in report
    assert "1 false negatives (malignant -> benign)" in report
    assert "1 false positives (benign -> malignant)" in report
    assert "row 40: malignant -> benign (malignant probability 0.052)" in report
    assert "row 363: benign -> malignant (malignant probability 0.823)" in report
    assert "no common feature cause is established" in report
    assert "threshold was not changed" in report
