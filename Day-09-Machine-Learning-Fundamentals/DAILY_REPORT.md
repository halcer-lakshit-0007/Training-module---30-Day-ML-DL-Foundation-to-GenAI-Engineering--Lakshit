# Daily Report — Day 09

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 09 — Machine Learning Fundamentals |
| **Status** | Implementation complete; evidence and test output saved |

## Topics learned

- Distinguished supervised classification from regression and unsupervised tasks.
- Used TF-IDF and one-hot encoding inside training-fitted pipelines.
- Selected macro-F1 as a class-balanced primary metric and balanced accuracy as
  a supporting metric.
- Compared a naïve model against a text-and-categorical classifier.
- Used confusion matrices and misclassified examples for error analysis.

## What I can explain without notes

Precision and recall, cross-validation, the purpose of a naïve baseline, and
why a confusion matrix exposes more than accuracy alone. See
[`docs/day09_viva_answers.md`](docs/day09_viva_answers.md).

## Implementation completed

- Built a standalone CLI project with a fixed chronological split.
- Trained and evaluated a most-frequent baseline and TF-IDF logistic regression
  with the same split and preprocessing discipline.
- Saved per-class precision, recall, F1, macro metrics, confusion matrices,
  and misclassified test examples.
- Added collision-safe output writing and focused tests.
- Added five-fold training-only cross-validation and final-test error analysis.

## Tests and experiment results
The suite contains 7 focused tests and passes with `python -m pytest -q -W
error`. Actual CLI and test output is saved in `logs/experiment_output.txt`
and `logs/test_results.txt`.

| Model | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| Most-frequent baseline | 0.062 | 0.070 |
| TF-IDF logistic regression | 0.990 | 0.987 |

The TF-IDF logistic regression model is preferred because it substantially
outperformed the most-frequent baseline on validation and held out test data.

## One bug or challenge and root cause

The strongest text model can make the synthetic benchmark look unrealistically
easy because the generator repeats category-specific descriptions. The report
and README call this out rather than presenting the score as production
performance.

## One design decision and why

Macro-F1 was selected as the primary metric because routing quality should give
all five ticket categories equal weight. The final test period remains untouched
for model selection.

## Blocker and what I tried

No external data or credentials are required. If dependencies are missing,
install `requirements.txt` in a virtual environment.

## Tomorrow's plan

Move to model-training best practices for supervised learning, including
regularization and cross-validation.
