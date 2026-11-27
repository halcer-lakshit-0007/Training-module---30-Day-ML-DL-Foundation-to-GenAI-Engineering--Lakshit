# Day 08 Workflow Report — Ticket Category Prediction

## Problem specification

At ticket intake, predict one of five canonical categories for one newly created
ticket so that it can be routed promptly. The target is `category`; the primary
metric is macro-F1 because each category should count equally despite modest
class-count differences. Balanced accuracy is reported as a secondary metric.
The model is not used to make customer-impacting decisions without human review.

## Audit and preparation

- Read 1212 CSV rows; retained 1172 after curation.
- Removed blank IDs: 3; later repeated ticket IDs:
  12.
- Missing targets: 23; unrecognized targets:
  0; `tech` aliases normalized:
  6.
- Invalid `created_at` values: 4.
- Exact duplicate rows: 0.
- Retained class counts: Account: 243, Billing: 236, Product: 203, Shipping: 249, Technical: 241.
- Repeated-description rows retained across the dataset: 1172
  (21 unique descriptions).

Blank and unsupported targets are not imputed. Repeated ticket IDs are reduced to
their first occurrence before splitting. Missing descriptions are retained as
empty text; categorical text is stripped and normalized without learning
statistics from later periods.

## Split strategy and results

Fixed chronological windows model deployment on future tickets: train ends
before 2025-08-01, validation spans 2025-08-01 through 2025-09-30, and the final
test starts 2025-10-01. The windows are reproducible and preserve temporal order.
The three splits contain 690, 180, and
302 rows, respectively.

| Split | Date range | Rows |
|---|---|---:|
| Train | 2025-01-03 to 2025-07-31 | 690 |
| Validation | 2025-08-01 to 2025-09-30 | 180 |
| Test | 2025-10-01 to 2025-12-31 | 302 |

`TfidfVectorizer` and `OneHotEncoder` are inside a scikit-learn `Pipeline` and
are fitted only on training rows. The final test period is not used to choose
features or tune model settings. The most-frequent dummy classifier is the
reference baseline.

| Model | Split | Rows | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|
| most_frequent_baseline | validation | 180 | 0.062 | 0.200 |
| tfidf_logistic_regression | validation | 180 | 0.990 | 0.990 |
| most_frequent_baseline | test | 302 | 0.070 | 0.200 |
| tfidf_logistic_regression | test | 302 | 0.987 | 0.987 |

## Leakage controls and limitations

- Available-at-intake features only: `description`, `channel`, and `priority`.
- Excluded identifiers (`ticket_id`, `customer_id`) to prevent memorization.
- Excluded `assigned_team` because it is a routing outcome and a direct category
  proxy in this synthetic generator.
- Excluded `updated_at`, response/resolution times, `customer_rating`,
  `reopen_count`, and `status` because they may be known only after intake.
- Duplicate ticket IDs are removed before the time split, so an ID cannot cross
  partitions.
- Repeated descriptions do cross time windows. They are valid intake text, but
  this generated dataset reuses a small set of category-specific templates;
  consequently, scores can substantially overstate performance on real,
  previously unseen customer language. Treat this as a workflow demonstration,
  not evidence of production readiness.
- The fixed date boundaries depend on this 2025 dataset. A new data window
  requires reviewing class coverage and selecting new cutoffs before evaluation.
