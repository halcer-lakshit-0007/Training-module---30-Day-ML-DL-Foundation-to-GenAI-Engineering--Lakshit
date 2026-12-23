# Day 17 Technical Viva

1. **What are queries, keys and values?**  
   Queries represent what a position is looking for, keys represent what a
   position contains, and values carry the actual information to be aggregated.
   Attention computes a weighted sum of values, where the weights come from a
   similarity score between each query and every key.

2. **Why scale attention scores?**  
   For large `d_k`, the dot products grow in magnitude, pushing softmax into
   regions with very small gradients. Dividing by $\sqrt{d_k}$ keeps the
   variance stable and the gradients larger.

3. **What is causal masking?**  
   Causal masking sets attention scores for future positions to $-\infty$
   before softmax, so each token can only attend to itself and earlier tokens.
   This is required in autoregressive decoder models that generate one token
   at a time.

4. **Why do Transformers need positional information?**  
   Self-attention is permutation-invariant: it treats the input as a set, not
   a sequence. Positional encodings or embeddings inject ordering information
   so the model can distinguish "the cat sat" from "sat the cat".

5. **Why can attention cost grow quickly with sequence length?**  
   The attention matrix has shape `(seq_len, seq_len)`, so compute and memory
   cost are $O(n^2)$ per layer. Doubling the sequence length quadruples the
   attention cost. This is the motivation for sparse and linear attention
   variants.