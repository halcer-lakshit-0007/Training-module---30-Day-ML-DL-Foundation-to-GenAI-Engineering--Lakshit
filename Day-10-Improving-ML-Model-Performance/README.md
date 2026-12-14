# Improving ML Model Performance — Day 10

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 10 — Improving ML Model Performance |
| **Task** | Run controlled, validation-led changes to the Day 09 classifier |
| **Selection metric** | Validation macro-F1 |

## Purpose

This project varies one model factor at a time from the Day 09 TF-IDF logistic
regression reference. It reports train/validation behavior, per-class
validation metrics, the chosen configuration, and one final evaluation of that
configuration on held-out test data.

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
python -m ticket_tuning
python -m pytest -q -W error
```

For alternate input/output locations:

```bash
python -m ticket_tuning path/to/tickets.csv --output-dir path/to/reports
```

The default input is the Day 01 synthetic dataset. Outputs go to `reports/`:
input audit, train/validation experiment table, training and validation
per-class metrics, validation confusion/error analysis, final selected test
metrics/confusion/error analysis, and a narrative report.

## Experiment design

The Day 09 configuration is the reference: balanced class weights, `C=1`,
TF-IDF unigrams and bigrams. Candidates change exactly one factor: remove class
weights, strengthen regularization (`C=0.1`), weaken regularization (`C=10`), or
use unigrams only. All candidates use the same fixed chronological split,
training-only preprocessing and random seed.

Train and validation macro-F1 are compared to identify possible overfit/underfit
signals; the difference is a diagnostic rather than a formal learning curve.
Selection ranks validation macro-F1 first, balanced accuracy second, lower log
loss third, and the original reference as the final tie-break. Only the
selected model is refitted on train plus validation and evaluated on test,
once. Test scores are not used to select or retune candidates.

The reference retains Day 09's default TF-IDF tokenization and treats an
individual blank description as an empty text vector. If the entire training
corpus is tokenless, it uses a fixed sentinel to prevent an empty-vocabulary
failure; this fallback is shared across candidates.

## Metrics and limitations

Macro-F1 is primary because all five categories have equal importance.
Per-class precision, recall and F1 plus balanced accuracy expose class-level
trade-offs. Class weights alter training loss and may increase one class's
recall at the cost of precision elsewhere. No resampling is used.

The saved aggregate tables additionally include accuracy, macro/weighted/micro
precision-recall-F1, log loss, multiclass Brier score, top-2 accuracy, Matthews
correlation coefficient, and macro one-vs-rest ROC-AUC when all classes are
represented. Per-class metrics include specificity, false-positive/
false-negative rates, and one-vs-rest AUC. If an evaluation split lacks a
class, its AUC is left undefined rather than fabricating a score. Balanced
accuracy averages recall for classes present in that split; support values
make missing classes visible. The top-1 prediction is argmax probability; no
thresholds are tuned.

The generated dataset repeats category-specific ticket descriptions. High
scores therefore do not establish generalization to real tickets. Date windows
and selected settings are specific to this exercise. Treat the outcome as a
reproducible learning experiment, not deployment evidence.

## Acceptance evidence

| Requirement | Implementation | Evidence |
|---|---|---|
| Change one factor at a time | Four variants each alter only weighting, `C`, or n-gram range from the reference | `reports/experiment_table.csv` |
| Select using validation; protect test | Validation chooses; only selected pipeline is evaluated once on test | `tests/test_experiments.py`, `reports/performance_report.md` |
| Report class-level behavior | Train/validation per-class metrics for every candidate and final selected test metrics | `reports/training_per_class.csv`, `reports/validation_per_class.csv`, `reports/final_test_metrics.csv` |
| Avoid unsupported improvement claims | Report compares every validation score against the Day 09 reference | `reports/performance_report.md` |
| Document trade-offs | Per-class precision/recall, false positive/negative rates, confusion matrices and feature/regularization rationale | `reports/`, experiment report |

For this dataset, the `C=10` variant tied the reference on validation macro-F1
and balanced accuracy, but had lower validation log loss and Brier score. It
was selected by the predefined probability-quality tie-break; this is not a
macro-F1 improvement claim. The unrounded scores and rationale are in the
experiment table.
