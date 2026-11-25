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

The repository contains **35 passing test cases** across four test modules. The focused cases include the two code-review regressions: numeric overflow must not turn into a silently missing value, and output-path collisions must not overwrite the source.

| Test module | Cases covered |
|---|---|
| `tests/test_processor.py` — 17 | Normalization, output dtypes, missing-value preservation and input immutability; 12 invalid-value variants including a 1,000-digit rating and numeric overflow; duplicate IDs ignoring case and whitespace; required fields and description length; missing/duplicate schema headers; absent optional numeric columns |
| `tests/test_pipeline.py` — 14 | Day 03 sample yields 7 valid/3 rejected without changing raw data; missing required headers and extra CSV fields; malformed quoting; header-only input and short rows; quality counts and missingness; separate output files; collision rejection for all seven generated outputs; symlink alias collision and source-byte preservation |
| `tests/test_analytics.py` — 2 | Hand-checked priority/status/category/rating summaries; empty summaries and input immutability |
| `tests/test_cli.py` — 2 | CLI succeeds and writes the expected processed outputs; collision exits nonzero and preserves input bytes |

Test command: `python -m pytest -q -W error`. Result: **35 passed** in `logs/test_results.txt`. The default CLI run reads 10 sample records (7 valid, 3 rejected); its output is in `logs/cli_output.txt`.

## 4. Bug or Challenge and Root Cause

The review exposed two boundary cases: a very large integer rating could become `NA` during numeric coercion without a rejection reason, and a generated CSV could resolve to the input path. The parser now rejects non-empty unrepresentable numeric tokens, and the writer validates all resolved output paths before writing. Regression tests assert stable reasons and verify source-file hashes remain unchanged on collisions.

## 5. Design Decision

Invalid ticket rows are excluded from the clean dataset and recorded in a separate rejection report. This keeps downstream aggregates from silently including invalid records, while retaining enough row-level context (record number, ticket ID and issue names) to make cleaning auditable without duplicating free-text customer data.

## 6. Personal Study Reflection

- **What I can explain without notes:** Review `docs/day06_viva_answers.md` and complete this reflection after practising the answers.
- **Study duration and topics learned:** _Record actual study time and learning in your own words._
- **Blocker and what I tried:** The available system Python is 3.9.6 without Pandas or pytest, and its seeded pip was too old for editable `pyproject.toml` installs. A project virtual environment was created, dependencies installed, pip upgraded in that environment, and editable installation plus the CLI were verified.
- **Tomorrow's plan:** Review the results, rehearse the viva questions, and continue with the next module.
