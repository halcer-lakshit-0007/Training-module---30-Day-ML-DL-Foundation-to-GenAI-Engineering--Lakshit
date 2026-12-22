from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from day16_gru.analysis import run_experiment
from day16_gru.app import create_app
from day16_gru.data import CORPUS, build_vocabulary, make_text_split, make_windows
from day16_gru.modeling import GRUNextToken


def test_windows_align_input_and_next_target():
    ids = np.array([1, 2, 3, 4, 5])
    x, y = make_windows(ids, 3)
    assert x.tolist() == [[1, 2, 3], [2, 3, 4]]
    assert y.tolist() == [[2, 3, 4], [3, 4, 5]]


def test_vocabulary_and_split_shapes_are_documented():
    vocab = build_vocabulary("abcba")
    assert vocab.size == 4
    split = make_text_split(CORPUS, window_size=12)
    assert split.train_x.shape == split.train_y.shape
    assert split.validation_x.shape == split.validation_y.shape
    assert split.test_x.shape == split.test_y.shape
    assert split.train_x.shape[1] == 12


def test_gru_forward_probabilities_and_training_are_finite():
    model = GRUNextToken(vocab_size=12, hidden_size=8)
    x = np.array([[1, 2, 3], [4, 5, 6]])
    y = np.array([[2, 3, 4], [5, 6, 7]])
    states, probabilities = model.forward(x)
    assert states.shape == (4, 2, 8)
    assert probabilities.shape == (2, 3, 12)
    assert np.allclose(probabilities.sum(axis=2), 1.0)

    train_x = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
    train_y = np.array([[2, 3, 4], [3, 4, 5], [4, 5, 6]])
    result = model.train(train_x, train_y, train_x[:2], train_y[:2], epochs=2)
    assert len(result.epochs) == 2
    assert np.isfinite(result.train_loss).all()
    assert np.isfinite(result.validation_loss).all()


def test_end_to_end_writes_required_evidence(tmp_path: Path):
    result = run_experiment(tmp_path)
    assert set(result.output_paths) == {
        "training_history.csv",
        "tensor_shapes.csv",
        "model_metrics.csv",
        "generated_samples.txt",
        "experiment_report.md",
    }
    history = pd.read_csv(result.output_paths["training_history.csv"])
    shapes = pd.read_csv(result.output_paths["tensor_shapes.csv"])
    metrics = pd.read_csv(result.output_paths["model_metrics.csv"])
    report = result.output_paths["experiment_report.md"].read_text()
    assert len(history) == 25
    assert set(shapes["tensor"]) >= {"train_x", "train_y", "probabilities"}
    assert "NumPy GRU" in metrics["model"].tolist()
    assert "future-information leakage" in report
    assert "Teacher forcing" in report


def test_api_path_and_query_parameters():
    client = TestClient(create_app())
    assert client.get("/tickets/42").json() == {"ticket_id": 42}
    assert client.get("/tickets", params={"priority": "High", "limit": 10}).json() == {
        "priority": "High",
        "limit": 10,
    }
    bad_path = client.get("/tickets/not-an-integer")
    bad_query = client.get("/tickets", params={"limit": "many"})
    assert bad_path.status_code == 422
    assert bad_query.status_code == 422
    assert "detail" in bad_path.json()
