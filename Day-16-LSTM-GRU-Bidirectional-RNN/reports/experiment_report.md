# Day 16: LSTM, GRU & Bidirectional RNN

## Data and alignment

- Character vocabulary size: 29
- Window size: 12
- Corpus characters: 241
- Split: 70% train, 15% validation, 15% test by contiguous character position.
- Each target is `input[position + 1]`; no token target is shifted across windows.

## Model

- NumPy character-level GRU with 32 hidden units.
- Reset gate controls candidate-history influence; update gate mixes candidate with old state.
- Adam optimizer, 25 epochs, batches of 64, and gradient clipping.
- Teacher forcing is used during training: the true target text supplies the sequence labels, while generated text is used for free-running samples.

## Results

- Validation accuracy: 0.292
- Validation perplexity: 93.155
- Test accuracy: 0.287
- Test perplexity: 176.932

Perplexity is a probability-calibration metric. Next-token accuracy alone does not measure grammar, factuality, usefulness, or fluency.

## Bidirectional limitation

A bidirectional model sees both past and future tokens. It is appropriate for whole-sequence offline tasks such as named-entity labeling or document classification. It is inappropriate for causal real-time next-token prediction if the backward pass receives tokens that have not yet been observed, because that creates future-information leakage.

## Generated sample

`Support tickets describe a probseful evidence. The inpued scr thevidence. Th`

Generated text is a stochastic prediction and must be interpreted cautiously.
