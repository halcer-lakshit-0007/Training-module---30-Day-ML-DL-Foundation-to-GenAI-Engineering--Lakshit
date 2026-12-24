# Day 18 Technical Viva

1. **What does next-token prediction mean?**  
   The model receives a sequence of tokens and learns to predict the next token
   at each position. During training, the target is the actual next token from
   the training text. During inference, the model generates one token at a time,
   feeding each new token back as input.

2. **Why can a fluent answer still be wrong?**  
   Fluency comes from the model's ability to produce grammatically and
   stylistically plausible continuations. Factuality depends on whether the
   training data contained the correct information. The model has no internal
   "truth" check — it produces the most probable completion, which may be
   plausible but false (hallucination).

3. **What is the difference between pretraining and fine-tuning?**  
   Pretraining is the initial stage where a model learns general language
   patterns from a large, diverse corpus via next-token prediction.
   Fine-tuning is a subsequent stage where the pretrained model is trained
   further on a narrower, task-specific dataset (e.g., instruction-following
   pairs or domain-specific text) to adapt its behaviour.

4. **How does a context window limit an application?**  
   The context window determines how many tokens the model can consider at
   once. If a prompt exceeds the window, the beginning is truncated or the
   model cannot attend to it. This limits applications that need long
   documents, extended conversations, or retrieval-augmented generation with
   many retrieved passages.

5. **What is the difference between temperature and max tokens?**  
   Temperature controls the randomness of token selection: higher temperature
   flattens the probability distribution, making less likely tokens more
   probable. Max tokens caps the output length by stopping generation after a
   fixed number of new tokens. Temperature affects quality; max tokens affects
   length.