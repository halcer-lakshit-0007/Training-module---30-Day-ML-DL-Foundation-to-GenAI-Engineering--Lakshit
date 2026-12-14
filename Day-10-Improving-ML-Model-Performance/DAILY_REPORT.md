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
  train-validation gap for each candidate.
- Saved validation per-class scores and evaluated the validation-selected model
  once on the final test period.
- Added output collision protection, tests and reproducible logs/reports.

## Tests and experiment results

The 6-test suite passes with `python -m pytest -q -W error`; actual output is
saved in `logs/test_results.txt`. CLI and measured candidate results are saved
in `logs/experiment_output.txt` and `reports/`.

| Candidate | Validation macro-F1 |
|---|---:|
| Day 09 reference | 0.990 |
| Unweighted classes | 0.990 |
| Stronger regularization (`C=0.1`) | 0.990 |
| Weaker regularization (`C=10`) | 0.990 |
| Unigrams only | 0.990 |

No tested change improved the reference validation score, so it remains
selected. All candidates achieved validation macro-F1 0.990 (rounded); the
reference's one-time final test macro-F1 was 0.987. Full class-level results
are saved in `reports/performance_report.md`.

## One bug or challenge and root cause

The reference model already performs strongly on this synthetic data. Small
configuration changes may not improve validation performance, so experiment
results are reported honestly rather than treating every tuning attempt as an
improvement.

## One design decision and why

Only validation performance chooses the model. The selected model is then
refitted on train plus validation and scored once against held-out test data,
avoiding repeated test-guided tuning.

## Blocker and what I tried

No external data or credentials are required. If the default Day 01 CSV is
unavailable, pass a compatible CSV path explicitly.

## Tomorrow's plan

Continue the 30-day curriculum with the next assigned module.
