from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from day17_transformers.analysis import run_experiment
from day17_transformers.app import create_app
from day17_transformers.attention import (
    MultiHeadAttention,
    causal_mask,
    scaled_dot_product_attention,
    single_head_trace,
)


def test_scaled_dot_product_output_shapes():
    seq_len, d_k, d_v = 4, 8, 16
    rng = np.random.default_rng(17)
    q = rng.normal(0, 1, (seq_len, d_k))
    k = rng.normal(0, 1, (seq_len, d_k))
    v = rng.normal(0, 1, (seq_len, d_v))
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (seq_len, d_v)
    assert weights.shape == (seq_len, seq_len)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_causal_mask_is_upper_triangular():
    mask = causal_mask(5)
    assert mask.shape == (5, 5)
    assert not mask[0, 0]
    assert mask[0, 1]
    assert not mask[2, 2]
    assert mask[2, 3]
    assert not mask[4, 4]
    assert not mask[4, 0]


def test_causal_mask_blocks_future():
    seq_len, d_k, d_v = 4, 8, 8
    rng = np.random.default_rng(17)
    q = rng.normal(0, 1, (seq_len, d_k))
    k = rng.normal(0, 1, (seq_len, d_k))
    v = rng.normal(0, 1, (seq_len, d_v))
    mask = causal_mask(seq_len)
    out, weights = scaled_dot_product_attention(q, k, v, mask)
    assert np.allclose(weights[0, 1:], 0.0), "first token cannot attend to future"
    assert weights[1, 0] > 0.0, "second token can attend to past"
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_multi_head_attention_shapes():
    batch, seq_len, d_model, num_heads = 2, 6, 16, 2
    rng = np.random.default_rng(17)
    x = rng.normal(0, 1, (batch, seq_len, d_model))
    mha = MultiHeadAttention(d_model, num_heads)
    out, weights = mha.forward(x)
    assert out.shape == (batch, seq_len, d_model)
    assert weights.shape == (batch, num_heads, seq_len, seq_len)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_multi_head_causal_shapes():
    batch, seq_len, d_model, num_heads = 2, 6, 16, 2
    rng = np.random.default_rng(17)
    x = rng.normal(0, 1, (batch, seq_len, d_model))
    mha = MultiHeadAttention(d_model, num_heads)
    mask = causal_mask(seq_len)[None, None, :, :]
    out, weights = mha.forward(x, mask)
    assert out.shape == (batch, seq_len, d_model)
    assert np.allclose(weights[0, 0, 0, 1:], 0.0)


def test_single_head_trace_has_all_fields():
    trace = single_head_trace(6, 8, 8)
    assert trace.queries.shape == (6, 8)
    assert trace.keys.shape == (6, 8)
    assert trace.values.shape == (6, 8)
    assert trace.scores.shape == (6, 6)
    assert trace.weights.shape == (6, 6)
    assert trace.output.shape == (6, 8)


def test_end_to_end_writes_evidence(tmp_path: Path):
    result = run_experiment(tmp_path)
    expected = {
        "attention_shapes.csv",
        "mha_shapes.csv",
        "bidirectional_weights.csv",
        "pretrained_info.csv",
        "experiment_report.md",
    }
    assert set(result.output_paths) == expected
    shapes = pd.read_csv(result.output_paths["attention_shapes.csv"])
    assert set(shapes["tensor"]) >= {"queries", "keys", "values", "scores", "attention_weights", "output"}
    report = result.output_paths["experiment_report.md"].read_text()
    assert "Attention vs Recurrence" in report
    assert "Causal masking" in report
    assert "Multi-head attention" in report
    assert "distilgpt2" in report or "transformers" in report or "not available" in report


def test_pydantic_ticket_api():
    client = TestClient(create_app())
    response = client.post("/tickets", json={
        "title": "Login issue",
        "description": "Cannot log in after password reset",
        "priority": "High",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == 1
    assert data["title"] == "Login issue"
    assert data["priority"] == "High"
    assert data["validated"] is True


def test_pydantic_validation_error():
    client = TestClient(create_app())
    response = client.post("/tickets", json={
        "title": "",
        "description": "",
    })
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any("title" in str(err["loc"]) for err in detail)


def test_pydantic_response_model_differs_from_input():
    """TicketOut has an id and validated field that TicketIn does not."""
    from day17_transformers.app import TicketIn, TicketOut
    in_fields = set(TicketIn.model_fields.keys())
    out_fields = set(TicketOut.model_fields.keys())
    assert "id" in out_fields - in_fields
    assert "validated" in out_fields - in_fields