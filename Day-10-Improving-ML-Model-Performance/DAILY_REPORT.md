# Daily Report — Day 10

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 10 — Improving ML Model Performance |
| **Status** | Controlled experiment implementation and verification |

## Topics learned

- Compared training and validation scores as a first diagnostic for fit.
- Varied class weighting, regularization strength, and text n-grams separately.
- Selected candidates using validation macro-F1 and class-level metrics.
- Preserved test data for the final selected model's one-time evaluation.
- Recorded each configuration, rationale, metrics, and error evidence.

## What I can explain without notes

Overfitting, validation vs test discipline, the effect of class weights, and why
lower accuracy can still be preferable when macro-F1 or important-class recall
improves. See [`docs/day10_viva_answers.md`](docs/day10_viva_answers.md).

## Implementation completed

- Added five controlled configurations against the Day 09 reference.
- Captured train/validation macro-F1, validation balanced accuracy and
  train-validation gap for each candidate, plus accuracy, weighted/micro
  metrics, log loss, Brier score, top-2 accuracy, MCC and ROC-AUC.
- Saved train/validation per-class scores and confusion/error evidence; evaluated
  the validation-selected model once on the final test period.
- Added output collision protection, tests and reproducible logs/reports.

## Tests and experiment results

The 15-test suite passes with `python -m pytest -q -W error`; actual output is
saved in `logs/test_results.txt`. CLI and measured candidate results are saved
in `logs/experiment_output.txt` and `reports/`.

| Candidate | Validation macro-F1 | Validation log loss |
|---|---:|---:|
| Day 09 reference | 0.990 | 0.117 |
| Unweighted classes | 0.990 | 0.117 |
| Stronger regularization (`C=0.1`) | 0.990 | 0.561 |
| Weaker regularization (`C=10`) | 0.990 | 0.036 |
| Unigrams only | 0.990 | 0.118 |

No variant improved classification macro-F1. `C=10` was selected because it
tied the reference on macro-F1 and balanced accuracy while substantially
improving validation log loss and Brier score. Its one-time final test macro-F1
was 0.984. This is a probability-quality improvement on validation, not a
classification-F1 improvement. Validation log loss changed from 0.117 to
0.036 and Brier score from 0.021 to 0.009; final test log loss was 0.057.
Full class-level and aggregate results are saved in
`reports/performance_report.md`.

## One bug or challenge and root cause

The reference model already performs strongly on this synthetic data. An
initial defensive change mapped every isolated blank description to a sentinel,
which changed the Day 09 baseline behavior. The pipeline now keeps individual
blank descriptions as empty vectors and uses the sentinel only when the entire
training corpus is tokenless. Post-selection test error review found several
errors with blank text and one high-confidence text/label disagreement; this
is documented as a data limitation and was not used to retune on test data.

## One design decision and why

Validation macro-F1 is primary, followed by balanced accuracy and log loss as
tie-breaks. The selected model is then refitted on train plus validation and
scored once against held-out test data, avoiding test-guided tuning.

## Blocker and what I tried

No external data or credentials are required. If the default Day 01 CSV is
unavailable, pass a compatible CSV path explicitly.

## Tomorrow's plan

Continue the 30-day curriculum with the next assigned module.
