# Day 18: GenAI & LLM Fundamentals

## Model and tokenizer

**Model**: distilgpt2

**Parameters**: 81.9M (DistilGPT-2)
**Context window**: 1024 tokens
**Vocabulary**: 50257 tokens

## Tokenization

Tokenization splits text into subword units (BPE for GPT-2). Character count and token count differ because common words are single tokens while rare or unknown words are split into multiple tokens.

**Samples**: see `tokenization_samples.csv`

## Inference controls

- **Temperature**: Lower values (0.2) produce more deterministic output; higher values (0.9) increase diversity but also risk incoherence.
- **Top-p (nucleus sampling)**: Only tokens whose cumulative probability reaches `p` are considered. A lower `p` reduces randomness.
- **Max new tokens**: Caps output length but does not control quality.
- **Do sample**: When False, the model always picks the most likely token (greedy decoding), which can produce repetitive text.

See `temperature_comparison.csv` for temperature comparison.

## Evaluation

Evaluated 5 prompts. Detected 2 failure(s).

Failure modes checked: empty output, repetition, and hallucination-likely (factual claims that may be incorrect).

**Limitations**:
- A small model (DistilGPT-2) has limited knowledge and coherence.
- Automatic failure detection is heuristic and may miss or misclassify.
- Outputs are not cherry-picked; all evaluation records are included.

## Safety and reliability

- **Hallucinations**: LLMs can generate fluent but factually wrong answers. Evaluation outputs should be verified against external sources.
- **Prompt injection**: Untrusted input in prompts can override instructions. Always separate system prompts from user-supplied text.
- **Privacy**: Generated text may memorise training data. Never input personal or sensitive data without safeguards.
- **Grounding**: Use retrieval-augmented generation (RAG) to ground outputs in verified context rather than relying on parametric knowledge alone.
- **Cherry-picking**: Single examples do not represent overall quality. Report systematic evaluations, not best-case outputs.

## Trade-offs

| Setting | Low value | High value |
|---|---|---|
| Temperature | Deterministic, repetitive | Diverse, may be incoherent |
| Top-p | Focused, predictable | Broad, creative |
| Max tokens | Short output | Long output, higher cost |
| Do sample (False) | Greedy, safe | Diverse, varied |
