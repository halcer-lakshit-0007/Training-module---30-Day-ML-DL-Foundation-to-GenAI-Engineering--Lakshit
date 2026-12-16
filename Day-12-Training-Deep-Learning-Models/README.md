# Training Deep Learning Models — Day 12

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 12 — Training Deep Learning Models |
| **Task** | Repeated, controlled optimizer and learning-rate experiments on the Day 11 ANN |
| **Selection metric** | Mean validation binary cross-entropy over three seeds |

## Purpose and controls

This project reuses the one-hidden-layer NumPy ANN from Day 11 and varies two
training factors: optimizer (`sgd`, momentum SGD, Adam) and learning rate.
Each comparison changes one factor at a time where possible. The data split,
30 → 16 → 1 architecture, batch size 32, early-stopping patience, and maximum
epoch count remain fixed. Five settings are repeated with seeds 42, 43, and 44
to report mean and standard deviation rather than over-interpreting one run.
Each epoch uses a seeded permutation of training rows, so mini-batch order is
reproducible; validation and test partitions are not used for updates. More
epochs allow additional optimization but can increase overfitting risk, which
is why a fixed epoch cap and validation early stopping are recorded.

## Setup

Run from this folder. The requirements install the sibling Day 11 package
editable so this project uses the same ANN implementation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run and test

```bash
python -m day12_training
python -m pytest -q -W error
```

To write elsewhere:

```bash
python -m day12_training --output-dir path/to/reports
```

The run saves repeated trial metrics, all train/validation epoch curves, an
aggregate mean/standard-deviation table, a one-row final test score, and the
generated report under `reports/`. It also rechecks the two validation error
rows documented in Day 11 and records their seed-42 outcomes in
`previous_error_review.csv`; this diagnostic does not change model selection.

## Hypotheses and experiment matrix

| Setting | Change | Hypothesis |
|---|---|---|
| SGD, LR 0.03 | Day 11 reference | Control |
| Momentum SGD, LR 0.03 | Optimizer only | Momentum may accelerate progress along consistent gradient directions |
| Adam, LR 0.03 | Optimizer only | Adaptive steps may help, but this rate may be too aggressive for Adam |
| SGD, LR 0.01 | Learning rate only | Lower rate may be steadier but underfit within the epoch budget |
| SGD, LR 0.1 | Learning rate only | Higher rate may converge faster or overshoot and destabilize validation loss |

These are hypotheses, not expected outcomes. Batch size is held at 32; a
larger batch reduces updates per epoch and often yields a less noisy gradient,
but can change generalization and optimization dynamics. This matrix does not
isolate batch-size effects.

## Protocol and interpretation

The same stratified Day 11 train/validation/test split and training-only
scaler are used for every run. Each trial selects its checkpoint by validation
loss. Experiment settings are compared by mean validation binary
cross-entropy, with mean validation ROC-AUC as a tie-break. The selected
configuration's seed-42 model is evaluated once on test after selection.
Test metrics are not used to select the optimizer, learning rate, or epoch.

`learning_curves.csv` records the train and validation loss/accuracy at every
epoch for every seed. Compare the curves across the matrix: a training loss
that falls while validation loss rises can suggest overfitting; both remaining
high may be consistent with underfitting or inadequate optimization. These
patterns are diagnostics, not proof. `experiment_summary.csv` reports mean
and sample standard deviation over three seeds. A single run is not enough to
claim a stable improvement, and three seeds are still only a small variability
estimate.

If training loss falls while validation loss rises, early stopping is the
first mitigation in this setup; weight decay or dropout could then be tested
in a new controlled experiment. If both losses remain high, reducing
regularization or improving optimization/model capacity is more appropriate.
Image-style data augmentation is not suitable for these tabular features.
This project does not claim measured dropout, weight-decay, or augmentation
effects.

Runtime is measured wall-clock training time and is sensitive to machine load.
The test result is one model run (seed 42), not an average over all seeds.
Day 11 used the same fixed test split, so any day-to-day test comparison is
retrospective and is not an independent holdout estimate.
Malignant recall is reported because false negatives matter in this task, but
the dataset and model are educational and not suitable for clinical decisions.

## Reproducibility and limitations

The project pins NumPy, SciPy, scikit-learn, and pytest; the report records
their versions, Python version, split seed, training seeds, and fixed
hyperparameters. Identical versions and seeds make comparisons repeatable
within the same numerical environment; hardware and BLAS differences can
still cause small changes.

## Acceptance evidence

| Requirement | Evidence |
|---|---|
| Clear hypotheses and controlled factors | `src/day12_training/config.py`, `reports/run_report.md` |
| Saved train/validation curves and metrics | `reports/learning_curves.csv`, `reports/trial_metrics.csv` |
| Careful overfit/underfit interpretation | Per-epoch curves and validation-minus-training loss discussion in `reports/run_report.md` |
| Repeated, reproducible comparisons | Three seeds per configuration, aggregate mean/SD, pinned versions |
| Validation-led conclusion | Prespecified mean validation-loss selection; one test score for selected seed-42 model only |

See [the Day 12 viva answers](docs/day12_viva_answers.md) for learning-rate,
early-stopping, batch-size, optimizer, and repeated-run explanations.
