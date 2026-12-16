# Machine Learning Fundamentals — Day 09

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 09 — Machine Learning Fundamentals |
| **Task** | Compare baseline models for ticket-category prediction |
| **Primary metric** | Macro-F1 |

## Purpose

This project trains a naïve most-frequent baseline and a TF-IDF logistic
regression classifier on information available at ticket intake. Both use the
same chronological train, validation, and test splits. It reports per-class
precision, recall, F1, confusion matrices, and final-test misclassifications.

## Setup

Run from this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

```bash
python -m ticket_ml
python -m pytest -q -W error
```

The default source is the Day 01 synthetic ticket CSV. Generated evidence is
written to `reports/`: audit, macro metrics, per-class metrics, confusion
matrices, misclassified test tickets, and the experiment report.

## Evaluation decisions

- Macro-F1 is the primary metric because every canonical category counts equally.
- Precision and recall are inspected per class to distinguish false routing
  from missed tickets.
- Five-fold shuffled stratified cross-validation estimates stability on
  training data only.
- The validation period is used for model comparison only; the test period is
  held out and never used for fitting or tuning.
- Preprocessing remains inside scikit-learn pipelines and is fit on training
  rows only.
- The fixed split is train before 2025-08-01, validation in August–September,
  and test from 2025-10-01 onward.
- Model choice is based on validation macro-F1 only; test scores are reported
  afterward as the final estimate and do not guide selection.

  ## Acceptance criteria

  | Requirement | Implementation | Evidence |
  |---|---|---|
  | Consistent data split | Every model receives the same chronological partitions | `src/ticket_ml/data.py`, `reports/split_metrics.csv` |
  | Correct metrics | Macro-F1 is primary; per-class precision, recall, F1, and balanced accuracy support interpretation | `reports/model_metrics.csv`, `reports/experiment_report.md` |
  | No test-set tuning | Preprocessing and models fit training rows; test rows are evaluation-only | `src/ticket_ml/modeling.py`, experiment report |
  | Misclassification inspection | Final-test errors are summarized by class pair and missing-description pattern | `reports/experiment_report.md`, `reports/misclassified_examples.csv` |
  | Evidence-based model choice | Model is chosen only from validation macro-F1; test metrics are final estimates | Experiment report and split metrics |

## Assumptions and limitations

The overlap audit finds 20 distinct non-empty test descriptions and all 20
also occur in training; all 298 non-empty test rows reuse a training
description. The synthetic generator repeats category-specific templates, so
this chronological holdout does not estimate generalization to unseen text.
The experiment demonstrates baseline methodology and error analysis, not
production accuracy. Human review remains required for any routing use.
