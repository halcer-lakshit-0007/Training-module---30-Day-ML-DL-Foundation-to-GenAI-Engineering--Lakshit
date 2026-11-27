# Data Science Workflow & Leakage Prevention — Day 08

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 08 — Data Science Workflow & Leakage Prevention |
| **Task** | Predict a ticket category using only information available at intake |
| **Input** | Day 01 deterministic synthetic ticket dataset |

## Purpose and acceptance criteria

This project defines the prediction task, audits the source, uses a time-ordered
train/validation/test split, and compares a simple baseline with a text and
categorical-feature classifier. The preprocessing pipeline is fitted only on
the training period.

| Requirement | Implementation | Evidence |
|---|---|---|
| Define a target, prediction time, and useful metric | `category` at ticket intake; macro-F1 is primary | `reports/workflow_report.md` |
| Audit missing labels, duplicates, classes, and dates | Explicit row counts and canonical label handling | `reports/data_audit.csv`; tests |
| Justify a reproducible split | Fixed chronological windows for future-ticket evaluation | `src/ticket_workflow/data.py`; report |
| Fit preprocessing only on training rows | TF-IDF and one-hot encoding are inside a scikit-learn `Pipeline` | `src/ticket_workflow/modeling.py`; train-only vocabulary test |
| Identify target leakage and duplicate leakage | Exclude post-outcome/proxy fields and remove repeated IDs before splitting | Report; feature and split tests |
| Save results and actual test output | Audit, scores, report, test and CLI logs | `reports/`, `logs/` |

## Project structure

```text
Day-08-Data-Science-Workflow-Leakage-Prevention/
├── src/ticket_workflow/
│   ├── data.py        audit, label normalization, and time split
│   ├── modeling.py    baseline, train-only preprocessing, and metrics
│   ├── reporting.py   report generation and safe output writes
│   ├── analysis.py    workflow orchestration
│   └── cli.py         command-line interface
├── reports/           generated audit, split metrics, and workflow report
├── logs/              saved test and CLI output
├── docs/              viva answers
└── tests/              focused leakage and workflow regressions
```

## Problem specification

At ticket intake, predict one of five canonical categories (`Account`, `Billing`,
`Product`, `Shipping`, or `Technical`) for one new ticket so it can be routed
promptly. Use `description`, `channel`, and `priority`, which are available at
intake in this exercise. Macro-F1 is the primary metric so each class has equal
weight; balanced accuracy is secondary. This is a learning experiment, not an
automated customer-impacting decision system.

## Setup

Requires Python 3.9+. Run commands from this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

The requirements install the shared Day 06 path-safety helper and pinned
Pandas/scikit-learn/pytest dependencies. Keep the neighboring Day 06 project in
the repository.

## Run and test

```bash
python -m ticket_workflow
python -m pytest -q -W error
```

An alternate CSV and output folder can be supplied:

```bash
python -m ticket_workflow path/to/tickets.csv --output-dir path/to/reports
```

The default input is
`../Day-01-Python-Engineering-Ticket-Data-Pipeline/data/tickets_synthetic.csv`.
Generated outputs are `data_audit.csv`, `split_metrics.csv`, and
`workflow_report.md`. A destination that aliases the input is rejected before
any report is written. Regression tests also cover every output collision,
symlink aliases, CLI failure/source preservation, missing required columns,
unusable labels/dates, missing split classes, and blank or previously unseen
feature values.

## Data decisions and leakage controls

- The source contains 1,212 rows. The workflow retains 1,172 after excluding
  blank ticket IDs, later rows with repeated ticket IDs, missing/unsupported
  labels, and invalid `created_at` values. Six `tech` labels are explicitly
  normalized to `Technical`; blank labels are not imputed.
- The fixed time boundaries are train before 2025-08-01, validation from
  2025-08-01 through 2025-09-30, and test from 2025-10-01 onward. The resulting
  row counts are 690/180/302. Class coverage is checked in each split, and
  repeated IDs are removed before partitioning.
- `ticket_id` and `customer_id` are identifiers and are not model features.
  `assigned_team` is excluded as a routing outcome and direct category proxy in
  this generator. `updated_at`, response/resolution times, customer rating,
  reopen count, and status may be known only after intake and are excluded.
- The TF-IDF vocabulary and categorical encoder are learned within the training
  pipeline. Unknown validation/test categories are ignored by the encoder.
- No test data is used to fit preprocessing or train either model. Hyperparameters
  are fixed in advance; validation/test metrics are recorded as evaluation,
  not used for iterative tuning.

## Experiment and limitations

For the supplied deterministic dataset, the classifier reached validation
macro-F1 **0.990** and test macro-F1 **0.987**; the most-frequent baseline
reached **0.062** and **0.070**, respectively. These unusually strong scores are
not evidence of production performance: the generator repeats only 20
category-specific description templates, and repeated descriptions appear
across all time periods. Description is genuinely available at intake, but the
synthetic templates make the task much easier than classification of new,
unseen customer language. The report calls out this limitation and the score
must not be presented as a realistic deployment estimate.

Also, time cutoffs and class coverage are specific to this 2025 sample. Recheck
coverage and define cutoffs before evaluating a new data period. See
[`reports/workflow_report.md`](reports/workflow_report.md), the saved
[`logs/test_results.txt`](logs/test_results.txt), and
[`logs/workflow_output.txt`](logs/workflow_output.txt) for actual run evidence.
