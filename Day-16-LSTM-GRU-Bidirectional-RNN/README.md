# LSTM, GRU & Bidirectional RNN — Day 16

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 16 — LSTM, GRU & Bidirectional RNN |
| **Task** | Character-level next-token prediction |
| **Primary metric** | Validation perplexity |

## What this project does

This project trains a small NumPy character-level GRU on a fixed support-ticket
corpus. It builds a character vocabulary, creates aligned input/target windows,
uses a contiguous 70/15/15 split, trains with teacher forcing, calculates
accuracy and perplexity, and generates cautious continuation samples.

The implementation documents the reset/update gates and includes bidirectional
context limitations. It also includes a FastAPI add-on for integer path
parameters and typed optional query parameters.

## Setup

```bash
cd "Day-16-LSTM-GRU-Bidirectional-RNN"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

```bash
python -m day16_gru
python -m pytest -q -W error
```

The run writes `reports/training_history.csv`,
`reports/tensor_shapes.csv`, `reports/model_metrics.csv`,
`reports/generated_samples.txt`, and `reports/experiment_report.md`.

## FastAPI add-on

```bash
uvicorn day16_gru.api:app --reload
```

- `GET /tickets/{ticket_id}` validates an integer path parameter.
- `GET /tickets?priority=High&limit=10` accepts optional typed query parameters.
- A bad integer or limit produces an automatic HTTP 422 response.
- FastAPI derives the 422 response from Pydantic validation and includes
  field-location and validation-detail information for the client.

Open `http://127.0.0.1:8000/docs` for the interactive API.

## Alignment and assumptions

For each window, `y[t]` is the character immediately after `x[t]`. No future
target is used during an input row. The corpus is intentionally small and
repeated characters are allowed. The contiguous split limits window overlap
within the corpus; target windows are local and train/validation/test segments
do not overlap.

## Evaluation and limitations

Perplexity and token accuracy are measures of held-out next-token probability.
They do not establish factuality, grammar quality, usefulness, or fluency.
Generated samples are stochastic and may be repetitive or incorrect.

Bidirectional RNNs combine past and future context and are suitable for
whole-sequence offline tasks. They are unsafe for causal real-time
next-token prediction if the backward pass uses tokens not yet observed.

See [the GRU information flow](docs/gru_information_flow.md),
[the technical viva](docs/day16_viva_answers.md), and
[the generated report](reports/experiment_report.md).
