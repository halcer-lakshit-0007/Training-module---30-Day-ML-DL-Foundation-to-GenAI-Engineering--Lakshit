# Recurrent Data Flow

For a binary sequence `x = [x1, x2, ..., xt]`, the RNN starts with
`h0 = 0`. At every time step:

```text
ht = tanh(xt @ Wx + ht-1 @ Wh + bh)
            |            |          |
        batch x 1     batch x H   H
```

At the final time step:

```text
z = hT @ Wy + by
probability = sigmoid(z)
```

The recurrent weight matrices `Wx`, `Wh`, and `bh` are shared and reused for
every step. Only the input and hidden state change. The output head `Wy` maps
the final hidden state to one binary probability.

Tensor dimensions:

- `x`: `(batch, time)`
- `xt`: `(batch, 1)`
- `ht`: `(batch, hidden_size)`
- `Wx`: `(1, hidden_size)`
- `Wh`: `(hidden_size, hidden_size)`
- `Wy`: `(hidden_size, 1)`
- output: `(batch,)`

During backpropagation through time, gradients move from the output back over
all time steps. Shared parameters receive contributions from every step.
