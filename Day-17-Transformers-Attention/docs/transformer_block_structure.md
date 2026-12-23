# Transformer Block Structure

```
Input (seq_len, d_model)
        │
   ┌────▼────┐
   │  Layer   │
   │  Norm    │
   └────┬────┘
        │
   ┌────▼────┐
   │ Multi-  │
   │ Head    │  ← residual connection from input
   │ Attn    │
   └────┬────┘
        │
   ┌────▼────┐
   │  Layer   │
   │  Norm    │
   └────┬────┘
        │
   ┌────▼────┐
   │ Feed-   │
   │ Forward │  ← residual connection from MHA output
   │ (MLP)   │
   └────┬────┘
        │
   Output (seq_len, d_model)
```

## Key operations

1. **Multi-Head Self-Attention**: Projects input into Q, K, V per head,
   computes scaled dot-product attention, concatenates heads, and projects
   output. A residual connection adds the original input.

2. **Feed-Forward (MLP)**: Two linear layers with a ReLU/GELU activation in
   between, typically expanding the hidden dimension 4×. A residual connection
   adds the attention output.

3. **Layer Normalisation**: Applied before each sub-layer (pre-norm) or after
   each sub-layer (post-norm). Pre-norm is more common in modern transformers.

4. **Positional Encoding**: Added to the input embeddings so the model knows
   token order. Can be sinusoidal (fixed) or learned.

## Architecture patterns

| Pattern | Attention type | Examples |
|---|---|---|
| Encoder-only | Bidirectional | BERT, RoBERTa |
| Decoder-only | Causal (masked) | GPT-2, LLaMA |
| Encoder-Decoder | Encoder: bidirectional; Decoder: cross-attn + causal | T5, BART |