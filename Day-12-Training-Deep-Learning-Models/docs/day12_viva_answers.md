# Day 12 technical viva

## 1. What happens if the learning rate is too high?

Updates can jump across a minimum, causing loss to oscillate or diverge. In a
binary network, very large logits can also saturate sigmoid outputs, making
useful gradient updates less effective. The high-rate experiment is a
sensitivity test; its result must be judged from both training and validation
curves over repeated seeds.

## 2. How does early stopping work?

After each epoch, evaluate a metric on validation data. Save a copy of the
weights when the monitored metric improves; stop when it fails to improve for
the patience window, then restore the best checkpoint. It limits training
after validation progress stalls, but it is not proof that the model
generalizes.

## 3. Why might a larger batch change optimization behaviour?

A larger batch averages gradients over more examples, so each update is often
less noisy, but there are fewer updates per epoch. That can change convergence
speed, stability, and generalization. Learning rate and batch size interact,
so changing both at once makes attribution difficult. Day 12 holds batch size
fixed and does not claim an empirical batch-size result.

## 4. Why is one run not always enough to claim a result?

Initialization and batch order affect training. A single favorable or
unfavorable run may reflect its random seed rather than the optimizer or
learning rate. Repeating each configuration over several seeds and reporting
mean and standard deviation shows some of this variability. Three runs are
still a small sample, not a definitive statistical test.

## Optimizers and learning rates

Plain SGD uses the current mini-batch gradient. Momentum adds a decaying
velocity from previous gradients, which can accelerate progress in consistent
directions. Adam tracks first and second gradient moments and adapts each
parameter's step size. These methods have different dynamics; no optimizer is
universally best. Compare controlled validation results and curves while
keeping the split, batch size, architecture, and stopping rule fixed.

## Choosing a generalization mitigation

When training loss continues to fall while validation loss rises, restore the
best validation checkpoint with early stopping; if the pattern persists,
test weight decay or dropout as a separate controlled change. When both losses
remain high, more optimization or model capacity may be appropriate, while
additional regularization could worsen underfitting. Image augmentation does
not naturally apply to these tabular features. Day 12 records these options
but does not claim to measure them.
