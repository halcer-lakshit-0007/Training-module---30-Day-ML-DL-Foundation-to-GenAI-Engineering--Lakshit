from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from day18_llm.analysis import run_experiment
from day18_llm.app import create_app
from day18_llm.errors import SchemaError
from day18_llm.inference import GenerationConfig, InferenceResult, generate, load_pipeline
from day18_llm.tokenization import inspect_tokenization, TokenizationSample


def test_tokenization_sample_fields():
    """TokenizationSample carries all fields."""
    s = TokenizationSample(
        text="hello", num_characters=5,
        token_ids=[1, 2], tokens=["h", "e"],
        num_tokens=2,
    )
    assert s.ratio == 2.5
    assert s.text == "hello"


def test_tokenization_with_mock():
    """Simulate tokenization inspection with a simple mock."""
    class MockTokenizer:
        def encode(self, text):
            return [ord(c) for c in text[:3]]

        def convert_ids_to_tokens(self, ids):
            return [chr(i) for i in ids]

    samples = inspect_tokenization(MockTokenizer(), ["abc", "xy"])
    assert len(samples) == 2
    assert samples[0].num_tokens == 3
    assert samples[0].num_characters == 3
    assert samples[1].num_tokens == 2


def test_inference_result_shapes():
    """InferenceResult carries expected fields."""
    cfg = GenerationConfig(temperature=0.5)
    result = InferenceResult(
        prompt="test",
        generated_text=" output",
        full_output="test output",
        model_name="mock",
        config=cfg,
    )
    assert result.prompt == "test"
    assert result.generated_text == " output"
    assert result.model_name == "mock"


def test_inference_fallback_when_pipe_none():
    """generate returns a descriptive result when pipe is None."""
    result = generate(None, "test prompt")
    assert "(pipeline not available)" in result.generated_text


def test_load_pipeline_returns_none_on_error():
    """load_pipeline returns None when transformers is broken."""
    pipe = load_pipeline("nonexistent-model-xyz-12345")
    assert pipe is None


def test_end_to_end_writes_evidence(tmp_path: Path):
    """Experiment writes all expected files."""
    result = run_experiment(tmp_path)
    expected = {
        "tokenization_samples.csv",
        "temperature_comparison.csv",
        "evaluation_results.csv",
        "experiment_report.md",
    }
    assert set(result.output_paths) == expected

    token_df = pd.read_csv(result.output_paths["tokenization_samples.csv"])
    assert set(token_df.columns) >= {"text", "num_characters", "num_tokens", "ratio", "token_ids"}

    report = result.output_paths["experiment_report.md"].read_text()
    assert "Hallucinations" in report
    assert "Prompt injection" in report or "prompt injection" in report
    assert "Temperature" in report


def test_api_create_ticket_201():
    """POST /tickets returns 201 on success."""
    client = TestClient(create_app())
    resp = client.post("/tickets", params={"title": "Login issue", "description": "Cannot log in"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["id"] == 1
    assert data["title"] == "Login issue"


def test_api_create_ticket_400_empty_fields():
    """Empty title or description triggers SchemaError -> 400."""
    client = TestClient(create_app())
    resp = client.post("/tickets", params={"title": "", "description": ""})
    assert resp.status_code == 400
    assert resp.json()["code"] == "SCHEMA_ERROR"


def test_api_get_ticket_404():
    """GET /tickets/{id} returns 404 for unknown tickets."""
    client = TestClient(create_app())
    resp = client.get("/tickets/999")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]


def test_api_400_invalid_priority():
    """Invalid priority returns 400."""
    client = TestClient(create_app())
    resp = client.post("/tickets", params={
        "title": "Test", "description": "Desc", "priority": "Urgent",
    })
    assert resp.status_code == 400
    assert "Invalid priority" in resp.json()["detail"]


def test_api_500_on_unexpected_error():
    """Unexpected exception returns 500 without exposing tracebacks."""
    app = create_app()

    @app.get("/crash")
    def crash():
        raise RuntimeError("boom")

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/crash")
    assert resp.status_code == 500
    assert "Internal server error" in resp.text


def test_schema_error_class():
    """SchemaError is a plain Exception subclass."""
    err = SchemaError("test error")
    assert str(err) == "test error"