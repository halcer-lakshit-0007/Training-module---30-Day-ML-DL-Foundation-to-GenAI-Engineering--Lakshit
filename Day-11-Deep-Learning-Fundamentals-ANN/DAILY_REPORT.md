# Daily Report — Day 11

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 11 — Deep Learning Fundamentals & ANN |
| **Status** | Implementation and verification complete |

## Topics learned

- Neural-network layers are matrix operations with learnable weights and biases.
- Activation functions add nonlinear behavior; sigmoid maps binary logits to probabilities.
- Backpropagation uses the chain rule to calculate parameter gradients.
- Mini-batch SGD applies repeated gradient-based parameter updates.
- Validation metrics can reveal overfitting and select a checkpoint without using test data.

## What I can explain without notes

The forward-pass tensor dimensions, how backpropagation obtains gradients,
why ReLU is used in a hidden layer, why a binary classifier uses sigmoid and
binary cross-entropy, and the difference between a batch and an epoch. See
[`docs/day11_viva_answers.md`](docs/day11_viva_answers.md).

## Implementation completed

- Built a 30 → 16 → 1 NumPy network with ReLU, sigmoid, binary cross-entropy,
  explicit backpropagation, and mini-batch SGD.
- Kept SGD as the Day 11 default while adding tested momentum-SGD and Adam
  optimizer options for controlled follow-up experiments.
- Used stratified train/validation/test partitions and fit `StandardScaler`
  only on training examples.
- Added validation-loss early stopping with restoration of the best
  validation checkpoint and one final test evaluation.
- Saved per-epoch train/validation curves, split metrics, five validation
  error or representative examples, and a generated run report.
- Checked the backpropagated gradients against finite-difference estimates.

## Tests and experiment results

Run `python -m pytest -q -W error`; actual output is saved in
`logs/test_results.txt`. The CLI result is saved in
`logs/experiment_output.txt`. The measured metrics and diagnostics are in
`reports/`.

| Split | Accuracy | Malignant recall | Malignant F1 | ROC-AUC | Binary cross-entropy |
|---|---:|---:|---:|---:|---:|
| Train | 0.9853 | 0.9685 | 0.9801 | 0.9986 | 0.0475 |
| Validation | 0.9825 | 0.9767 | 0.9767 | 0.9944 | 0.0861 |
| Test (one-time) | 0.9737 | 0.9286 | 0.9630 | 0.9907 | 0.1001 |

Validation selected the checkpoint at epoch 112; early stopping ended training
after 137 epochs. Five validation examples are saved, including two
misclassifications and three uncertain correct predictions. The test metrics
were computed once after restoring the validation-selected checkpoint.
The validation errors were one malignant-to-benign false negative (row 40,
probability 0.052) and one benign-to-malignant false positive (row 363,
probability 0.823). They occur in opposite directions, and this small set does
not establish a common feature cause; no threshold was tuned from the test set.

## One bug or challenge and root cause

The output sigmoid can overflow if implemented directly as `1 / (1 + exp(-z))`
for very negative logits. The implementation uses a numerically stable
piecewise sigmoid and computes binary cross-entropy from logits using
`logaddexp`, including a regression test with extreme logits.

## One design decision and why

The network's forward pass, loss, and gradients are implemented explicitly in
NumPy instead of delegated to a deep-learning framework. This keeps the
dimensions and chain-rule updates visible while using scikit-learn only for
dataset/split/scaling utilities and metrics.

## Blocker and what I tried

No external dataset or GPU is required. The bundled dataset makes the project
reproducible offline after dependencies are installed.

## Tomorrow's plan

Continue the 30-day curriculum with the next assigned module.
