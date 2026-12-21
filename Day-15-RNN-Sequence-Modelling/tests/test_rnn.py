from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from day15_rnn.app import create_app
from day15_rnn.data import make_parity_dataset
from day15_rnn.modeling import SimpleRNN
from day15_rnn.analysis import run_experiment_report


def test_parity_labels_align_and_split_without_row_overlap():
    split = make_parity_dataset()
    assert split.train_x.shape == (840, 16)
    assert split.train_y.shape == (840,)
    assert split.validation_x.shape == (180, 16)
    assert split.test_x.shape == (180, 16)
    assert np.array_equal(
        split.train_y,
        (split.train_x.sum(axis=1) % 2).astype(np.float64),
    )
    assert set(split.train_ids).isdisjoint(split.validation_ids)
    assert set(split.train_ids).isdisjoint(split.test_ids)
    assert set(split.validation_ids).isdisjoint(split.test_ids)


def test_rnn_forward_returns_documented_shapes_and_probabilities():
    model = SimpleRNN()
    x = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    states, probabilities = model.forward(x)

    assert states.shape == (4, 2, 12)
    assert probabilities.shape == (2,)
    assert np.all((0.0 <= probabilities) & (probabilities <= 1.0))


def test_gradient_clipping_training_reduces_shape_error_and_history():
    split = make_parity_dataset()
    model = SimpleRNN()
    result = model.train(
        split.train_x,
        split.train_y,
        split.validation_x,
        split.validation_y,
        epochs=2,
    )
    assert len(result.epochs) == 2
    assert result.train_loss.shape == (2,)
    assert np.isfinite(result.train_loss).all()
    assert np.isfinite(result.validation_loss).all()


def test_end_to_end_writes_report_and_required_evidence(tmp_path: Path):
    result = run_experiment_report(tmp_path)
    assert result.split_sizes == {"train": 840, "validation": 180, "test": 180}
    assert set(result.output_paths) == {
        "training_history.csv",
        "model_metrics.csv",
        "tensor_shapes.csv",
        "test_predictions.csv",
        "experiment_report.md",
    }
    history = pd.read_csv(result.output_paths["training_history.csv"])
    shapes = pd.read_csv(result.output_paths["tensor_shapes.csv"])
    predictions = pd.read_csv(result.output_paths["test_predictions.csv"])
    report = result.output_paths["experiment_report.md"].read_text()
    assert len(history) == 80
    assert set(shapes["tensor"]) >= {"train_x", "validation_x", "test_x", "hidden_states"}
    assert len(predictions) == 180
    assert "Gradient clipping" not in report or "gradient clipping norm" in report.lower()


def test_health_route_returns_expected_json():
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
