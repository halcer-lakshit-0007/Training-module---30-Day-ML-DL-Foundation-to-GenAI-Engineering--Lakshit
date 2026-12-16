# Day 11 ANN experiment report

## Dataset and split

The bundled scikit-learn breast-cancer dataset has 569 records and
30 numeric features. The target is binary, with
malignant encoded as positive (1). The stratified split contains
341 training, 114
validation, and 114 test records. `StandardScaler` is
fit on training features only; validation and test features are transformed
with that fitted scaler.

## Architecture and training

The network is 30 → 16 → 1:
`X (batch, 30) @ W1 (30, 16)`
produces hidden activations `(batch, 16)`, then
`hidden @ W2 (16, 1)` produces one logit per row. ReLU is
used in the hidden layer, sigmoid converts the output logit to a malignant
probability, and binary cross-entropy with logits is the training loss.

Mini-batch SGD settings: learning rate `0.03`, batch size
`32`, maximum `250` epochs, early-stopping
patience `25`, seed `42`. The best validation-loss
weights were restored from epoch 112; training
stopped early.
Per-epoch training/validation loss and accuracy are in `learning_curve.csv`.

## Final metrics

| Split | Samples | Accuracy | Malignant precision | Malignant recall | Malignant F1 | ROC-AUC | Binary cross-entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 341 | 0.9853 | 0.9919 | 0.9685 | 0.9801 | 0.9986 | 0.0475 |
| validation | 114 | 0.9825 | 0.9767 | 0.9767 | 0.9767 | 0.9944 | 0.0861 |
| test | 114 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9907 | 0.1001 |

The final test row is a one-time evaluation of the model selected by validation
loss; it is not used to select epochs or tune hyperparameters. Metrics use a
0.5 probability threshold for class labels. Malignant recall is important in
this task because a false negative misses a malignant case; accuracy is
reported alongside it rather than treated as the only objective.

## Validation diagnostics

`validation_diagnostics.csv` contains five validation examples, prioritizing
misclassifications and then uncertain correct predictions. It reports actual
and predicted labels, predicted malignant probability, confidence, and whether
each example was an error. 2 of these five selected examples were
misclassified. This diagnostic is based only on validation data.

## Reproducibility and limitations

NumPy parameter initialization and mini-batch shuffling use seed `42`;
scikit-learn stratified splitting uses the same fixed seed. Software versions
are pinned in `pyproject.toml`. Floating-point and BLAS implementations may
still produce small differences across hardware. This small, bundled dataset
is suitable for learning and does not establish clinical performance or
generalization to real clinical use.
