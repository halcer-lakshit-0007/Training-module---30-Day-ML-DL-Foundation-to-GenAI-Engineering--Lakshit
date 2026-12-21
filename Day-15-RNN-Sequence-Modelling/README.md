# RNN & Sequence Modelling — Day 15

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 15 — RNN & Sequence Modelling |
| **Task** | Binary parity classification for independently generated binary sequences |
| **Primary metric** | Validation accuracy |

## What this project does

This project implements a small tanh RNN in NumPy. Given a binary sequence of
16 time steps, the network predicts whether the sequence contains an odd number
of ones. It includes a most-frequent baseline and a 12-unit RNN, then evaluates
the RNN once on the fixed test partition.

The data consists of 1,200 independent generated sequences. A fixed
permutation gives 840 train, 180 validation, and 180 test rows. Each row is
the same sequence length, and no sequence is reused across partitions. This
avoids the overlapping-window leakage discussed in the task.

## Setup

Run from this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

```bash
python -m day15_rnn
python -m pytest -q -W error
```

To choose another report directory:

```bash
python -m day15_rnn --output-dir path/to/reports
```

The run writes model metrics, tensor shapes, epoch history, test predictions,
and the generated report under `reports/`.

## FastAPI add-on

Start the tiny ASGI app:

```bash
uvicorn day15_rnn.api:app --reload
```

Open `http://127.0.0.1:8000/health` or `http://127.0.0.1:8000/docs`.
The health route returns `{"status":"ok"}`.

## Implementation choices

- RNN input shape: `(batch, time)` for the binary sequence.
- Each time step uses an input vector `(batch, 1)`.
- Hidden state shape: `(batch, 12)`.
- The recurrent weight matrices are shared across all 16 steps.
- The final hidden state maps to one sigmoid probability.
- Backpropagation through time updates shared weights from every step.
- Global gradient-norm clipping limits exploding gradients.

The parity target depends on the entire sequence and is intentionally a
long-range dependency exercise. A basic tanh RNN may struggle to retain early
information. A weak result is therefore useful evidence of the limitation,
not an experiment failure.

See [the generated report](reports/experiment_report.md),
[recurrent data flow](docs/recurrent_data_flow.md), and
[the technical viva answers](docs/day15_viva_answers.md).
