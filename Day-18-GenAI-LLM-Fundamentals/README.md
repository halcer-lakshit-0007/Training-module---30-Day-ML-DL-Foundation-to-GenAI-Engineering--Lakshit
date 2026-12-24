# GenAI & LLM Fundamentals — Day 18

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 18 — GenAI & LLM Fundamentals |
| **Task** | LLM inference experiment with tokenization, evaluation and safety |
| **Primary metric** | Failure modes identified |

## What this project does

This project loads a pretrained HuggingFace model (DistilGPT-2), inspects
tokenization across varied inputs, runs controlled generation with different
temperature settings, evaluates a set of representative prompts, and records
failure modes (empty output, repetition, hallucination-likely answers).

No API keys or secrets are used — all inference runs locally.

## Setup

```bash
cd "Day-18-GenAI-LLM-Fundamentals"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

```bash
python -m day18_llm
python -m pytest -q -W error
```

The run writes reports under `reports/`.

## FastAPI add-on

```bash
uvicorn day18_llm.api:app --reload
```

- `POST /tickets` returns **201** on success, **400** for SchemaError
- `GET /tickets/{ticket_id}` returns **404** for unknown tickets
- Invalid priority returns **400** via `HTTPException`
- Unexpected errors return **500** without exposing Python tracebacks
- A custom handler maps `SchemaError` (domain exception) to clean 400 JSON

## Evaluation

The evaluation covers 5 representative prompts. Each output is checked for:

- **Empty output** — generated nothing
- **Repetition** — few unique tokens
- **Hallucination-likely** — factual claim that is probably incorrect

Outputs are not cherry-picked. All evaluation records are saved.

## Safety

- Hallucinations: fluent but factually wrong answers
- Prompt injection: untrusted input in prompts can override instructions
- Privacy: generated text may memorise training data
- Grounding: RAG can reduce hallucination risk
- Cherry-picking: report systematic evaluation, not best-case outputs

See [the technical viva](docs/day18_viva_answers.md) and
[LLM training stages](docs/llm_training_stages.md).