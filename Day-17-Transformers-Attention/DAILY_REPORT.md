# Daily Report — Day 17

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 17 — Transformers & Attention |
| **Status** | Implementation, reports, FastAPI add-on, and tests completed |

## Topics learned

- Why attention solves the long-range dependency problem of RNNs.
- Scaled dot-product attention: Q, K, V roles, score scaling, softmax.
- Multi-head attention and how heads split the d_model dimension.
- Causal masking for autoregressive decoding.
- Bidirectional vs causal attention and when each is appropriate.
- Positional encoding: why it is needed and how it works.
- Transformer block structure (MHA → FFN → residual → layer norm).
- Encoder-only, decoder-only, and encoder-decoder architecture patterns.
- Pretrained model inference with HuggingFace `transformers`.

## What I can explain without notes

- Q, K, V roles and why scaling by $\sqrt{d_k}$ is needed.
- Causal masking and how it blocks future information.
- Why positional encoding is necessary.
- The $O(n^2)$ cost of attention and its implication for long sequences.
- When bidirectional attention is safe (whole-sequence tasks) vs unsafe
  (causal streaming).

## Implementation completed

- NumPy scaled dot-product attention with optional causal mask.
- Multi-head attention with learned Q/K/V/O projections.
- Full tensor shape trace (single head and multi-head).
- Causal and bidirectional weight comparison.
- Pretrained DistilGPT-2 inference and configuration recording.
- FastAPI Pydantic request body with `TicketIn` / `TicketOut` response model.

## Tests and experiment results

```bash
python -m day17_transformers
python -m pytest -q -W error
```

All tests pass. Shape and weight evidence saved to `reports/`.

## One bug or challenge and root cause

The initial multi-head implementation used incorrect reshape/transpose order.
The input of shape `(batch, seq_len, d_model)` must be split into
`(batch, seq_len, num_heads, d_k)` and then transposed to
`(batch, num_heads, seq_len, d_k)` so the batch and head dimensions are
separate from the sequence dimension.

## One design decision and why

The attention mask is boolean (`True` = masked) and applied by adding a large
negative number to the score before softmax. This avoids modifying the
attention weight computation logic for different mask types.

## Blocker and what I tried

The HuggingFace `transformers` library requires a PyTorch or TensorFlow
backend. The project makes it an optional dependency and falls back to a
descriptive placeholder if it is not installed.

## Tomorrow's plan

Continue to Transformer hands-on fine-tuning or encoder-decoder model
application.