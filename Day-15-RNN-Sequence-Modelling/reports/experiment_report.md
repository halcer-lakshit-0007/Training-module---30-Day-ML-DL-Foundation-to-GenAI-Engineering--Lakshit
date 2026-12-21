# Day 15 RNN Experiment Report

## Task

Binary sequence classification: for a length-16 binary sequence,
predict whether it contains an odd number of ones. This is a toy long-range
dependency task: the target depends on every time step, not one position.

## Alignment and split

The input and target arrays align by row. The label is calculated as
`sum(sequence) mod 2`. The fixed random permutation divides the generated,
independent sequences into train (840), validation
(180), and test (180). There are no
overlapping windows, reused rows, or chronological cross-row leakage.

## Tensor shapes

- `train_x`: `(840, 16)`
- `train_y`: `(840,)`
- `validation_x`: `(180, 16)`
- `validation_y`: `(180,)`
- `test_x`: `(180, 16)`
- `test_y`: `(180,)`
- `hidden_states`: `(batch, 12) at final step`

- Each recurrent step uses `x[t]` shaped `(batch, 1)` and hidden state
  `(batch, 12)`.
- Shared `Wx`, `Wh`, and `bh` weights are reused at every time step.
- The network uses the final hidden state for one binary output.

## Training

- RNN: one tanh recurrent hidden layer with `12` units
- Epochs: `80`
- Learning rate: `0.05`
- Gradient clipping norm: `5.0`
- Seed: `42`

The run trained on train only and selected no hyperparameters from test.
The validation and test partitions do not update weights.

| Model | Split | Accuracy | Loss |
|---|---|---:|---:|
| Most frequent | validation | 0.511 | - |
| Most frequent | test | 0.539 | - |
| Simple RNN | validation | 0.533 | 0.723 |
| Simple RNN | test | 0.483 | 0.726 |

Actual final-epoch training and validation curves are in
`training_history.csv`. Test probabilities and predictions are in
`test_predictions.csv`.

## Limitations

Basic tanh RNNs can lose information about early time steps because
backpropagated gradients are repeatedly multiplied through recurrent weights.
This is a 16-step parity task, yet it can still be difficult to learn reliably;
a simple RNN may converge slowly or converge to weak baseline-like behavior.
Exploding gradients are controlled by global-norm clipping, but clipping does
not solve vanishing gradients or create long-term memory. Future work would
compare LSTM/GRU or a direct feature baseline with the same split.

## Compute constraints

This experiment runs on CPU using NumPy and 1,200 small sequences. It does not
require a GPU or deep-learning framework. Runtime depends on CPU and installed
BLAS; no GPU throughput is assumed.
