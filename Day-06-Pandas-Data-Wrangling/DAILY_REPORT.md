# Daily Report — Day 06

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 06 — Pandas Data Wrangling |
| **Developer** | Lakshit (HALCER) |
| **Status** | Implementation complete; review viva answers and personal study reflections |
| **Test result** | See `logs/test_results.txt` |

## 1. Topics Applied

| Topic | Application |
|---|---|
| Series/DataFrames | Explicit string, datetime, float and nullable integer columns; copy-before-transform |
| Cleaning | Trimming, case normalization, duplicate ID checks, category sentinel, numeric and date validation |
| Aggregation | Grouped priority, status and category summaries; rating frequency table |
| Data quality | Schema checks, rejected-row reasons, null counts, uniqueness and rejection rate |

## 2. Implementation Completed

- Added the standalone `ticket_wrangling` Pandas package and CLI.
- Preserved the Day 03 CSV as input under `data/raw/`; generated pipeline products are under `data/processed/`.
- Missing optional hours and ratings remain missing. Invalid rows are reported without copying customer/description text into rejection output.
- Documented schema, cleaning assumptions, setup, output files, limitations and the four viva questions.

## 3. Tests and Experiment Results

The repository contains **23 passing test cases** across four test modules. The focused cases are listed here so the report and checked-in tests describe the same coverage.

| Test module | Cases covered |
|---|---|
| `tests/test_processor.py` — 14 | Normalization, output dtypes, missing-value preservation and input immutability; 9 invalid-value variants (missing customer, unsupported priority/status, malformed date, negative/infinite/non-numeric hours, fractional/out-of-range rating); duplicate IDs ignoring case and whitespace; required fields and description length; missing/duplicate schema headers; absent optional numeric columns |
| `tests/test_pipeline.py` — 6 | Day 03 sample yields 7 valid/3 rejected without changing raw data; missing required headers and extra CSV fields; malformed quoting; header-only input and short rows; quality counts and missingness; separate output files without writing raw input |
| `tests/test_analytics.py` — 2 | Hand-checked priority/status/category/rating summaries; empty summaries and input immutability |
| `tests/test_cli.py` — 1 | CLI succeeds and writes the expected processed outputs |

Test command: `python -m pytest -q -W error`. Result: **23 passed** in `logs/test_results.txt`. The default CLI run reads 10 sample records (7 valid, 3 rejected); its output is in `logs/cli_output.txt`.

## 4. Bug or Challenge and Root Cause

The Day 03 sample has intentionally invalid rows and missing optional numeric fields. Treating every blank as zero would have altered means and hidden the difference between "not recorded" and a real zero. The pipeline instead retains missing numeric values and computes means over observed values only; tests check both the missing counts and expected group means.

## 5. Design Decision

Invalid ticket rows are excluded from the clean dataset and recorded in a separate rejection report. This keeps downstream aggregates from silently including invalid records, while retaining enough row-level context (record number, ticket ID and issue names) to make cleaning auditable without duplicating free-text customer data.

## 6. Personal Study Reflection

- **What I can explain without notes:** Review `docs/day06_viva_answers.md` and complete this reflection after practising the answers.
- **Study duration and topics learned:** _Record actual study time and learning in your own words._
- **Blocker and what I tried:** The available system Python is 3.9.6 without Pandas or pytest, and its seeded pip was too old for editable `pyproject.toml` installs. A project virtual environment was created, dependencies installed, pip upgraded in that environment, and editable installation plus the CLI were verified.
- **Tomorrow's plan:** Review the results, rehearse the viva questions, and continue with the next module.
