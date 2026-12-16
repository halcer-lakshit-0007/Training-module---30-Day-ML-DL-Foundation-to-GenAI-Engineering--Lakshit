# Daily Report — Day 12

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 12 — Training Deep Learning Models |
| **Status** | Controlled experiment implementation complete |

## Topics learned

- Training behavior depends on update count, batch size, shuffling, optimizer,
  and learning rate.
- Momentum accumulates useful gradient directions; Adam adapts updates using
  first and second moments.
- Validation curves and checkpointing help diagnose when generalization stops
  improving.
- Repeated seeds provide variability evidence beyond one run.

## What I can explain without notes

Why a high learning rate can overshoot, how early stopping restores the best
validation checkpoint, how batch size affects update noise and update count,
and why repeated seeds matter. See
[`docs/day12_viva_answers.md`](docs/day12_viva_answers.md).

## Implementation completed

- Reused the Day 11 ANN and added SGD, momentum-SGD, and Adam support while
  preserving plain SGD as its default.
- Declared optimizer and learning-rate hypotheses before training.
- Ran a five-setting one-factor-at-a-time matrix with three seeds per setting.
- Saved per-epoch curves, per-seed metrics, aggregate mean/standard deviation,
  environment details, and one selected-model test evaluation.

## Tests and experiment results

The warnings-as-errors test output is saved in `logs/test_results.txt`; actual
CLI output is in `logs/experiment_output.txt`. Detailed curves, comparisons,
and conclusions are in `reports/`.
Both the Day 11 and Day 12 suites passed together: **22 tests passed** with
warnings treated as errors.

| Experiment | Validation BCE (mean ± SD) | Validation accuracy (mean ± SD) | Best epoch (mean) |
|---|---:|---:|---:|
| SGD reference, LR 0.03 | 0.0848 ± 0.0082 | 0.9766 ± 0.0051 | 175.0 |
| Momentum SGD, LR 0.03 | 0.0846 ± 0.0122 | 0.9766 ± 0.0051 | 21.0 |
| Adam, LR 0.03 | **0.0761 ± 0.0063** | 0.9708 ± 0.0051 | 8.0 |
| SGD, LR 0.01 | 0.0941 ± 0.0089 | 0.9708 ± 0.0134 | 250.0 |
| SGD, LR 0.1 | 0.0833 ± 0.0087 | 0.9766 ± 0.0051 | 65.3 |

The selected configuration is chosen using mean validation loss only. The
test score is computed once for the selected seed-42 model and is not part of
the experiment comparison.

Adam had the lowest mean validation BCE and ROC-AUC, but its mean thresholded
validation accuracy and malignant recall were slightly below the SGD
reference. This is a metric tradeoff, not a universal optimizer win. The
lower-rate SGD candidate hit the epoch cap in all three runs and had the
highest validation BCE, consistent with slower optimization under this
budget. The selected model's single test run scored 0.9825 accuracy, 0.9524
malignant recall, 0.9756 malignant F1, 0.9967 ROC-AUC, and 0.0633 BCE.
For selected Adam, mean training BCE continued to fall after its best
checkpoint while validation BCE rose by 0.0337 before patience stopped all
three runs. That late-stage pattern is an overfitting warning; restoring the
best validation checkpoint prevents using the later weights. Full per-seed
curve comparisons are in `reports/learning_curves.csv` and
`reports/run_report.md`.

## Follow-up from the previous task report

The [Day 11 report](../Day-11-Deep-Learning-Fundamentals-ANN/reports/run_summary.md)
recorded two validation errors: row 40 (false negative, probability 0.052)
and row 363 (false positive, probability 0.823). Both remain misclassified by
the selected Day 12 seed-42 model; their new probabilities and predictions
are recorded in `reports/previous_error_review.csv`. No threshold was changed.
The Day 11 test metrics implied three false negatives; the Day 12 test
confusion matrix has two. Both days reused the same fixed test split, so this
is a retrospective comparison, not independent test-set evidence.

## One bug or challenge and root cause

Adam requires bias correction for its moving first and second moments. Without
correction, early updates are biased toward zero because both moment
accumulators start at zero. The implementation increments an update counter
and applies the standard bias corrections; optimizer tests verify finite,
deterministic updates.

## One design decision and why

Optimizer settings were added to the Day 11 `TrainingConfig` while keeping
plain SGD as the default. Day 12 can then reuse the exact same network,
backpropagation, split, and preprocessing rather than comparing copied model
implementations.

## Blocker and what I tried

The Day 12 setup installs the sibling Day 11 package editable, so both days
use one tested ANN implementation. No external dataset, GPU, or credentials
are required.

## Tomorrow's plan

Continue the 30-day curriculum with the next assigned module.
