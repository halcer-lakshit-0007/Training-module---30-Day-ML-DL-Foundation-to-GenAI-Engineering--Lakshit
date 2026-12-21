# Day 15 Technical Viva Answers

## 1. Why are RNNs unrolled through time?

Unrolling shows how the same recurrent parameters process a sequence step by
step. It makes the repeated hidden-state computation and
backpropagation-through-time dependencies explicit.

## 2. What does the hidden state represent?

It is a running compressed representation of inputs seen so far. It is not a
complete lossless copy of the sequence; later tanh transformations can discard
or overwrite information.

## 3. Why can gradients vanish?

Backpropagation repeatedly multiplies Jacobian factors from later steps back
through earlier steps. Singular values smaller than one cause gradients to
shrink with sequence length. This makes distant inputs weakly influence
weight updates.

Exploding gradients occur when those factors repeatedly grow. Gradient clipping
limits parameter-update size but does not give an RNN longer memory.

## 4. How can overlapping sequences create leakage?

If many sliding windows originate from the same source series and overlap across
train and validation, nearly identical rows can appear on both sides. The
evaluation can then test copied or strongly correlated future context rather
than unseen sequence sources.

This project uses independent generated sequences and a row-level split, so no
window overlaps between partitions. For real time series, split by source,
time boundary, or non-overlapping intervals.
