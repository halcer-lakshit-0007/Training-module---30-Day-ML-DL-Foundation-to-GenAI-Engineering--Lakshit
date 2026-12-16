# Day 11 technical viva

## 1. What is backpropagation calculating?

Backpropagation applies the chain rule from the loss backward through the
network to calculate each parameter's gradient. For binary cross-entropy with
a sigmoid output, the derivative with respect to the output logit simplifies
to `probability - target`. The hidden-layer gradient then passes through the
output weights and the ReLU derivative. The optimizer uses these gradients to
update the weights and biases.

## 2. Why can ReLU help with gradient flow?

For positive inputs, ReLU's derivative is 1, so it avoids repeatedly shrinking
gradients the way a saturated sigmoid can. Negative inputs have derivative 0,
so a unit can stop updating if it remains negative; this is one reason to
monitor training and validation behavior.

## 3. What is the difference between an epoch and a batch?

An epoch is one complete pass over the training set. A batch is the subset of
training rows used for one parameter update. With mini-batch SGD, an epoch
contains multiple batches; the last batch can be smaller if the row count is
not divisible by the batch size.

## 4. Why monitor validation loss?

Training loss measures fit to examples used for parameter updates; it cannot
reveal whether the model generalizes. Validation loss gives an estimate on
held-out examples and can reveal overfitting as training loss continues to
fall. In this project it selects the best epoch, while the separate test
partition remains unused until final evaluation.

## Forward pass and weight update

For each batch `X`, the model computes `Z1 = X @ W1 + b1`, applies
`A1 = ReLU(Z1)`, then computes output logits `Z2 = A1 @ W2 + b2`. Sigmoid
maps each logit to a probability. Binary cross-entropy measures the
probability error. Backpropagation calculates gradients of that loss with
respect to `W2`, `b2`, `W1`, and `b1`; mini-batch SGD updates each parameter
as `parameter -= learning_rate * gradient`.
