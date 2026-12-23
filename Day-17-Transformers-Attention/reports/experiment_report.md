# Day 17: Transformers & Attention

## Scaled dot-product attention trace

Sequence length 6, d_k=8, d_v=8

```
Q((6, 8)) @ K((6, 8).T) -> scores(6,6)
softmax(scores/2.8) -> weights(6,6)
weights @ V((6, 8)) -> output(6,8)
```

### Causal masking

Causal masking sets future positions to `-inf` before softmax, so each token only attends to itself and earlier positions. This is used in decoder-only autoregressive models.

### Bidirectional attention

Without a mask, every token can attend to every other token (past and future). This is used in encoder-only models like BERT and in the encoder block of encoder-decoder architectures.

## Multi-head attention

2 heads, d_model=16, d_k=8
MHA input: (2, 6, 16)
MHA output: (2, 6, 16)
MHA weights (causal): (2, 2, 6, 6)

## Pretrained inference

Pretrained model: **distilgpt2** (GPT2LMHeadModel, 81.9M parameters, vocab size 50257)

Sample input: `Support tickets`

Sample output: `Support tickets to the 2018 Winter Olympics and the 2017 Winter Olympics.`

## Trade-offs: Attention vs Recurrence

| Property | Attention | Recurrence |
|---|---|---|
| Context | Any pair of positions directly | Compressed through hidden state |
| Parallel | Yes (all positions) | Sequential (step by step) |
| Compute cost | $O(n^2 \cdot d)$ per layer | $O(n \cdot d^2)$ per step |
| Long sequences | Expensive quadratic cost | Linear per step, but hidden state may forget |
| Position info | Needs explicit encoding | Inherent in ordering |

Attention scales quadratically with sequence length, which makes it expensive for long sequences. Recurrence scales linearly per time step but cannot be parallelised across positions.
