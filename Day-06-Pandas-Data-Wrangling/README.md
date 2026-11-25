# Pandas Data Wrangling — Day 06

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 06 — Pandas Data Wrangling |
| **Status** | Implementation complete; test and CLI evidence in `logs/` |
| **Source data** | Day 03 ticket CSV, copied unchanged to `data/raw/tickets.csv` |

## 1. Purpose

A repeatable Pandas workflow for validating, cleaning and reporting on support-ticket data. The raw input remains in `data/raw/`; normalized valid rows, rejected-row explanations, data-quality measures and analytics are written separately to `data/processed/`.

## 2. Acceptance criteria

| Requirement | Implementation | Evidence |
|---|---|---|
| Reproducible, documented cleaning | Pure `clean_tickets` function; fixed normalization and validation rules below | `src/ticket_wrangling/processor.py`; tests |
| No unjustified missing-value replacement | Missing hours and ratings stay missing; rejected records carry explicit reasons | `test_processor.py`; `data_quality.csv` |
| Correct, testable aggregation | Fixed-order priority, status and category summaries plus a rating distribution | `src/ticket_wrangling/analytics.py`; `test_analytics.py` |
| Raw and processed data stay separate | Input is read-only; outputs use a distinct directory | `data/raw/`, `data/processed/`; pipeline tests |
| Edge cases covered | Schema, duplicate IDs, invalid categories/numbers/dates, malformed CSV, missingness and empty summaries | `tests/` |

## 3. Project structure

```text
Day-06-Pandas-Data-Wrangling/
├── data/
│   ├── raw/tickets.csv
│   └── processed/                 generated pipeline outputs
├── docs/day06_viva_answers.md
├── logs/                          test and CLI output
├── src/ticket_wrangling/
│   ├── schema.py                  required columns and category orders
│   ├── processor.py               non-mutating row cleaning
│   ├── pipeline.py                CSV validation, quality report, orchestration
│   ├── analytics.py               group summaries
│   ├── reporting.py               separate CSV outputs
│   └── cli.py                     command-line interface
└── tests/
```

## 4. Setup

Requires Python 3.9+.

```bash
cd Day-06-Pandas-Data-Wrangling
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## 5. Run

From this directory:

```bash
python -m ticket_wrangling
```

The default input is `data/raw/tickets.csv` and the default output directory is `data/processed/`. A different input or output directory can be supplied:

```bash
python -m ticket_wrangling path/to/tickets.csv --output-dir path/to/processed
```

The command reports counts and writes:

- `cleaned_tickets.csv`
- `rejected_rows.csv` (record number, ticket ID and issue names only; free-text fields are not copied)
- `data_quality.csv`
- `priority_summary.csv`, `status_summary.csv`, `category_summary.csv`, `rating_summary.csv`

Before writing, every output path is compared with the resolved input path, including existing filesystem aliases. If any output would overwrite the source, the command refuses the run with exit code 2 before writing any output. Expected input/schema errors also return exit code 2. The source CSV is never overwritten.

## 6. Schema and cleaning assumptions

Required columns: `id`, `customer`, `priority`, `category`, `status`, `description`, `created_at`. Optional columns: `resolution_time_hours`, `customer_rating`. Header names are trimmed and lower-cased; normalized duplicate or missing required names fail before data is processed. Extra columns are retained as trimmed text.

| Cleaned column | Expected dtype |
|---|---|
| `id`, `customer`, `priority`, `category`, `status`, `description` | pandas `string` |
| `created_at` | pandas datetime (`datetime64[ns]` for the supplied sample) |
| `resolution_time_hours` | `float64`, with missing values as `NaN` |
| `customer_rating` | nullable `Int64`, with missing values as `pd.NA` |

| Field | Rule |
|---|---|
| All text | Trim leading/trailing whitespace |
| `id` | Required; duplicates are rejected case-insensitively after trimming. The first occurrence is kept, even if it is later rejected for another issue |
| `customer` | Required; title-cased to follow the Day 03 ticket parser |
| `priority` | Required; case-insensitive `low`, `medium`, `high`, or `urgent`; invalid values reject the row |
| `status` | Required; case-insensitive `open`, `pending`, `resolved`, or `closed`; invalid values reject the row |
| `category` | Missing or unrecognized values become the explicit `unknown` sentinel, following Day 03's contract |
| `description` | Required; values longer than 500 characters reject the row |
| `created_at` | Required ISO 8601 date/time; invalid values reject the row and valid values become pandas datetime values |
| `resolution_time_hours` | Optional finite number >= 0; blank stays missing; invalid syntax, unrepresentable overflow, infinite or negative values reject the row |
| `customer_rating` | Optional whole number from 1 to 5; blank stays missing; invalid syntax, unrepresentable integers or out-of-range values reject the row |

Cleaning uses a copy of the input frame. Rejected rows are excluded from analytics; optional missing numeric values are excluded from means, not counted as zero. Each rejected row gets one or more stable, field-level issue descriptions.

## 7. Data-quality and aggregation outputs

`data_quality.csv` includes total, valid and rejected records, rejection rate, unique IDs, duplicate IDs, raw missing-value counts per known field, remaining optional-field missing counts, and the number of `unknown` categories in the cleaned data.

Each grouped summary includes a ticket count, mean resolution time, rated-ticket count and mean rating. Empty groups are present with count 0 and missing means. Group order is fixed (urgent/high/medium/low; open/pending/resolved/closed; billing/technical/account/general/unknown) so output does not depend on row order. The rating distribution includes `unrated`.

## 8. Test

```bash
python -m pytest -q -W error
```

Actual result: see [`logs/test_results.txt`](logs/test_results.txt). The canonical Day 03 CSV has 10 records: 7 valid and 3 rejected, consistent with the earlier ticket pipeline. Hand-checked category means include technical = 6.25 hours, billing = 3.0 hours and unknown = 1.5 hours.

## 9. Limitations

- The pipeline reads each CSV into memory and is intended for training-sized tabular data, not distributed or streaming workloads.
- The CLI refuses an output directory if any generated CSV path resolves to or aliases the input file; select a separate output directory.
- Dates are parsed as ISO 8601; locale-specific date guesses are deliberately not attempted.
- Category normalization intentionally collapses blank and unrecognized values to `unknown`; the quality report makes the resulting unknown-category count visible.
- The raw sample contains customer and description text. The rejection report avoids copying those free-text fields, but the raw source itself remains available in `data/raw/`.
