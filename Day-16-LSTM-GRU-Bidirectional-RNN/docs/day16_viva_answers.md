# Day 16 Technical Viva

1. **What does the LSTM cell state do?**  
   The cell state carries information across time steps with additive updates,
   making long-range information easier to retain than a purely tanh hidden state.

2. **How does a GRU differ structurally from an LSTM?**  
   A GRU combines the update and reset roles with an update gate and reset gate.
   It has no separate output gate or separate cell state. The LSTM explicitly
   separates cell state and hidden state and uses input, forget, and output gates.

3. **Why is bidirectional context inappropriate for some real-time tasks?**  
   The backward pass needs future tokens. A streaming causal predictor cannot
   see those tokens, so a bidirectional model would leak unavailable future
   information or require a delay that removes real-time behavior.

4. **Why is next-word prediction not enough to assess language quality?**  
   Accuracy or perplexity can capture held-out token probability but not factual
   correctness, fluency, instruction following, harmful behavior, calibration,
   or usefulness. Generated samples must be inspected and judged with broader
   metrics and human evaluation.
