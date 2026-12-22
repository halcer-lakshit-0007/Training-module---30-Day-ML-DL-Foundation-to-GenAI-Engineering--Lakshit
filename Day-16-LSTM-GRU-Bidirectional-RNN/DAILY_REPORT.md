# Daily Report — Day 16

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 16 — LSTM, GRU & Bidirectional RNN |
| **Status** | Implementation, reports, FastAPI add-on, and tests completed |

## Topics learned

- LSTM cell state and information flow through forget, input, and output gates.
- GRU reset and update gates and trade-offs versus LSTM state structure.
- Bidirectional context and future-information leakage.
- Character vocabularies, next-token windows, teacher forcing, perplexity, and
  cautious generation.

## What I can explain without notes

- What each GRU gate controls.
- Why the LSTM separates hidden and cell state.
- Why a whole-sequence bidirectional model is unsuitable for causal streaming.
- Why perplexity or next-token accuracy is not complete language-quality
  evidence.

## Implementation completed

- Built character vocabulary and aligned next-character windows.
- Split the corpus chronologically into 70/15/15 train/validation/test text.
- Implemented NumPy GRU forward/backward training with Adam and gradient
  clipping.
- Added stochastic continuation generation and result reports.
- Added typed FastAPI path and query parameters with automatic 422 responses.

## Tests and experiment results

Run:

```bash
python -m day16_gru
python -m pytest -q -W error
```

Generated history, tensor shapes, metrics, and sample output are saved under
`reports/`. The final metric values are produced by the rerunnable experiment,
not handwritten into the report.

The completed run used 241 corpus characters and a 29-character vocabulary:

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Token accuracy | 0.916 | 0.292 | 0.287 |
| Loss | 0.235 | 4.534 | 5.176 |
| Perplexity | - | 93.155 | 176.932 |

## One bug or challenge and root cause

The generated continuation routine initially needed the current context to
retain only the window of characters the model expects. It now passes a
one-row `(1, window_length)` array and reads the final-time probability vector.

## One design decision and why

A NumPy GRU keeps the exercise CPU-runnable and exposes gate and backpropagation
dimensions. The corpus is split by character position rather than shuffled
windows, avoiding artificial overlap between evaluation partitions.

## Blocker and what I tried

No framework model was assumed. The project implements forward and backward
passes directly, clips gradients, and validates shapes and probabilities with
pytest.

## Tomorrow's plan

Move to NLP sequence tasks and compare gated recurrent architectures or
pretrained transfer-learning alternatives.
