# Transformers & Attention — Day 17

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 17 — Transformers & Attention |
| **Task** | NumPy attention walkthrough and pretrained Transformer inference |
| **Primary metric** | Tensor shape consistency |

## What this project does

This project implements scaled dot-product attention and multi-head attention
in NumPy, traces tensor shapes through a complete attention head, applies
causal masking for autoregressive decoding, runs a pretrained DistilGPT-2
model via HuggingFace `transformers`, and compares attention with recurrence.

## Setup

```bash
cd "Day-17-Transformers-Attention"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

```bash
python -m day17_transformers
python -m pytest -q -W error
```

The run writes evidence under `reports/`.

## FastAPI add-on

```bash
uvicorn day17_transformers.api:app --reload
```

- `POST /tickets` accepts a JSON body validated with Pydantic `TicketIn`
- `TicketOut` response model adds `id` and `validated` fields not present in
  the input model
- Validation errors return automatic 422 responses with field-level detail

## Attention trace

Scaled dot-product attention with sequence length 6, d_k=8, d_v=8:

```
Q(6,8) @ K(6,8).T -> scores(6,6)
softmax(scores/2.828) -> weights(6,6)
weights @ V(6,8) -> output(6,8)
```

## Pretrained model

The project loads DistilGPT-2 (a small decoder-only Transformer) and generates
a continuation from a prompt. Configuration and sample output are saved.

## Trade-offs: Attention vs Recurrence

| Property | Attention | Recurrence |
|---|---|---|
| Context | Direct pairwise | Compressed hidden state |
| Parallel | Yes | Sequential |
| Compute | O(n²·d) | O(n·d²) |
| Long sequences | Quadratic cost | Linear per step, may forget |
| Position info | Explicit encoding | Inherent |

See [transformer block structure](docs/transformer_block_structure.md) and
[the technical viva](docs/day17_viva_answers.md).