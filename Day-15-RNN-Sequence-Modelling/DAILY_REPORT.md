# Daily Report — Day 15

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 15 — RNN & Sequence Modelling |
| **Status** | Implementation, reports, FastAPI add-on, and tests completed |

## Topics learned

- A sequence input is processed one time step at a time.
- Hidden state carries a summary of past observations.
- Unrolling exposes repeated weight matrices used through time.
- RNN gradients can vanish or explode over long sequences.
- Gradient clipping controls exploding gradients but does not solve vanishing
  gradients.

## What I can explain without notes

Why RNN weights are shared, why hidden state shape is `(batch, hidden_size)`,
how a basic RNN is backpropagated through time, and how overlapping sequences
can leak future information into training. See
[`docs/day15_viva_answers.md`](docs/day15_viva_answers.md).

## Implementation completed

- Built independent 16-bit parity sequences with aligned labels.
- Split 840 train, 180 validation, and 180 test sequences by row.
- Implemented a NumPy tanh RNN and backpropagation through time.
- Added global-norm gradient clipping.
- Saved shapes, epoch history, metrics, predictions, and a generated report.
- Added a FastAPI `/health` route and OpenAPI `/docs`.

## Tests and experiment results

Run output is saved in `logs/experiment_output.txt`; warnings-as-errors test
output is in `logs/test_results.txt`. Detailed CSV and Markdown evidence is in
`reports/`.

The result was a CPU-only NumPy experiment:

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Most frequent | 0.511 | 0.539 |
| Simple RNN | 0.533 | 0.483 |

The RNN did not beat the test baseline, which is an informative outcome for
this deliberately difficult 16-step parity task. Training history and test
predictions are retained as the authoritative output rather than a
hand-written score.

## One bug or challenge and root cause

The main implementation risk was correct reverse-time backpropagation: the
hidden-state list must retain `h_0` through `h_t`, and recurrent gradients must
use `dh_pre @ Wh.T`. The implementation was kept explicit and checked with
shape tests and finite-loss tests.

## One design decision and why

The parity task uses independent sequences rather than rolling windows. It
provides a clear long-range binary target and avoids introducing an
overlapping-window split that would need separate source-row boundaries.

## Blocker and what I tried

No GPU or deep-learning framework was assumed. A small self-contained NumPy
implementation keeps the exercise runnable on CPU and makes tensor operations
and backpropagation observable.

## Tomorrow's plan

Continue to LSTM/GRU sequence models and compare their ability to retain
long-range information.
