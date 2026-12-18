# Deep Learning Fundamentals & ANN — Day 11

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 11 — Deep Learning Fundamentals & ANN |
| **Task** | Explain and train a small ANN on structured data |
| **Positive class** | Malignant |

## Purpose and scope

This project implements a one-hidden-layer binary classifier using NumPy. The
forward pass, stable sigmoid, binary cross-entropy loss, gradient calculation,
and mini-batch SGD updates are explicit so the core mechanics are inspectable.
Scikit-learn is used only for the bundled dataset, stratified splitting,
training-only scaling, and ROC-AUC.

## Setup

Run from this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run and test

```bash
python -m ann_fundamentals
python -m pytest -q -W error
```

For another report directory:

```bash
python -m ann_fundamentals --output-dir path/to/reports
```

The run saves `learning_curve.csv`, `metrics.csv`,
`validation_diagnostics.csv`, and `run_summary.md` under `reports/`.

## Data and leakage controls

The project uses the built-in Wisconsin breast-cancer dataset (569 samples,
30 numeric features), so no external download, credentials, or private data
are needed. The task is binary classification; malignant is encoded as 1 so
malignant recall is directly visible. Stratified partitions are 60% train,
20% validation, and 20% test. The scaler is fit on training rows only; the
validation and test partitions are transformed with that fitted scaler.

The validation loss selects the best epoch, and its parameter checkpoint is
restored. The test set is evaluated once after checkpoint selection and is not
used for early stopping or model tuning.

## Architecture and tensor shapes

The network is **30 → 16 → 1**. For batch size `B`:

| Operation | Shape |
|---|---|
| Input `X` | `(B, 30)` |
| First weights `W1`, bias `b1` | `(30, 16)`, `(16,)` |
| Hidden pre-activation `Z1 = X @ W1 + b1` | `(B, 16)` |
| Hidden activation `A1 = ReLU(Z1)` | `(B, 16)` |
| Output weights `W2`, bias `b2` | `(16, 1)`, `(1,)` |
| Logits `Z2 = A1 @ W2 + b2` | `(B, 1)` |
| Sigmoid probability | `(B,)` |

ReLU is used in the hidden layer, and sigmoid maps the output logit to a
malignant probability. Binary cross-entropy with logits matches the binary
classification task. For multiclass tasks, a softmax output with
categorical cross-entropy is appropriate; regression usually uses a linear
output with a regression loss. Sigmoid is also common for independent
multi-label outputs.

## Training and evaluation

Mini-batch stochastic gradient descent uses seed 42, learning rate 0.03,
batch size 32, and at most 250 epochs. Early stopping monitors validation
binary cross-entropy (patience 25) and restores the best validation checkpoint.
The shared ANN implementation also supports momentum SGD and Adam; plain SGD
remains the default for this Day 11 baseline. `TrainingConfig` can freeze the
hidden layer while fitting a new output layer (`train_hidden_layer=False`),
as used by the Day 13 feature-extraction exercise.
The exact run, scores, learning curves, and at least five validation diagnostic
examples are summarized in `reports/`.

Accuracy is reported with malignant precision, recall, F1, ROC-AUC, and
binary cross-entropy. Malignant recall is important because false negatives
miss malignant cases; metrics do not turn this educational model into a
clinical tool. See [the viva answers](docs/day11_viva_answers.md) for the
forward pass, activations, gradients, batches, epochs, and validation-loss
rationale.

## Limitations

This compact model and small public dataset are for learning only. The
randomized split does not establish performance across hospitals, devices, or
patient populations; classifying medical data would require appropriate
clinical validation, calibration, privacy controls, and expert oversight.
Training results can vary slightly with numerical libraries and hardware.

## Acceptance evidence

| Requirement | Evidence |
|---|---|
| Tensor shapes and forward/backward pass | Architecture table, shape assertions, and finite-difference gradient check in `tests/test_ann_fundamentals.py` |
| Task-appropriate loss and metrics | Binary cross-entropy, malignant precision/recall/F1, ROC-AUC in `reports/metrics.csv` |
| Train and validation metrics | `reports/metrics.csv` and `reports/learning_curve.csv` |
| Leakage-aware preprocessing | `prepare_data` fits scaling on training rows; unit test checks fitted mean |
| Reproducibility | Fixed seed, dependency pins, configuration in `reports/run_summary.md` |
| Error/representative examples | Five validation cases plus false-negative/false-positive counts, class directions, and findings in `reports/run_summary.md` |
