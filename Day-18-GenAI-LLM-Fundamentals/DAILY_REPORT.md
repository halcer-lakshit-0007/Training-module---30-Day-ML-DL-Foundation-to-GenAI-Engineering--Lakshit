# Daily Report — Day 18

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 18 — GenAI & LLM Fundamentals |
| **Status** | Implementation, reports, FastAPI add-on, and tests completed |

## Topics learned

- Tokenization: subword splitting, BPE, why character count differs from token count.
- Next-token prediction as the core training objective.
- Pretraining vs instruction tuning vs fine-tuning vs preference tuning.
- Inference controls: temperature, top-p, max tokens, do sample.
- Hallucinations, prompt injection, privacy risks, and grounding.
- Status codes (200/201/400/404/422/500), HTTPException, custom error handlers.

## What I can explain without notes

- Next-token prediction and why it does not guarantee factuality.
- The difference between pretraining and fine-tuning.
- How temperature affects output diversity vs determinism.
- Why context windows limit long-document applications.
- Why raw Python tracebacks should never be exposed to API clients.

## Implementation completed

- Tokenization inspection across varied inputs (empty, short, long, numeric).
- HuggingFace inference wrapper with validated GenerationConfig.
- Temperature comparison (0.2 vs 0.9 vs 0.7) with controlled settings.
- Evaluation over 5 prompts with automatic failure detection.
- FastAPI with custom SchemaError handler (400), 201 on create, 404 on missing.

## Tests and experiment results

```bash
python -m day18_llm
python -m pytest -q -W error
```

All tests pass. Tokenization, temperature comparison, evaluation, and report
saved under `reports/`.

## One bug or challenge and root cause

The empty-string tokenization sample (len 0) caused a division-by-zero in the
characters-per-token ratio. Fixed by adding a zero-token guard that returns 0.0.

## One design decision and why

Secrets are never hard-coded. The project uses only local HuggingFace models
so no API keys are needed. This avoids the risk of committing credentials
and makes the experiment rerunnable without external dependencies.

## Blocker and what I tried

The macOS LibreSSL/urllib3 incompatibility prevented the `transformers` package
from loading at import time. Filtering the warning with pytest's
`filterwarnings` in pyproject.toml resolved the test-noise issue.

## Tomorrow's plan

Move to prompt engineering and in-context learning techniques.