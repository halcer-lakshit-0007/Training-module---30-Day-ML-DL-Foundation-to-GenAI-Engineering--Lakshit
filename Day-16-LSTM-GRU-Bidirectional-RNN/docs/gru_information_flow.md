# GRU Information Flow

At each character position, the GRU receives an one-hot character vector and
the previous hidden state.

- **Reset gate** decides how much of the previous hidden state participates in
  the new candidate state.
- **Candidate state** proposes a new summary of the current character and the
  reset-filtered history.
- **Update gate** interpolates between the previous hidden state and the new
  candidate state.

The output projection maps the resulting hidden state to a probability over
every character in the vocabulary. During training, the true next character is
used as the target. This is teacher forcing. During free-running generation,
the model repeatedly samples or selects from its own previous output.
