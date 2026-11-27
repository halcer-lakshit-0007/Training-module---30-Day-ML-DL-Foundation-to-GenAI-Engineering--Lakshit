# Daily Report — Day 08

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 08 — Data Science Workflow & Leakage Prevention |
| **Status** | Implementation complete; evidence and test output saved |
| **Test result** | See `logs/test_results.txt` |

## 1. Topics Applied

| Topic | Application |
|---|---|
| Problem framing | Defined category, ticket-at-intake prediction unit, and macro-F1 objective |
| Data audit | Counted missing/unsupported labels, duplicate IDs, invalid dates, aliases, and class sizes |
| Splitting | Used fixed chronological train, validation, and test date windows |
| Preprocessing | Fit TF-IDF and one-hot categories only through the training pipeline |
| Leakage prevention | Removed repeated IDs before splitting and excluded identifiers, routing outcomes, and post-outcome fields |
| Baseline comparison | Compared most-frequent prediction against TF-IDF plus logistic regression |

## 2. Implementation Completed

- Added a standalone CLI project using Day 01 synthetic tickets and the Day 06
  shared source/output collision guard.
- Kept 1,172 of 1,212 source rows after label, ID, and date checks. Normalized
  six `tech` aliases to `Technical`; dropped later duplicate IDs before splitting.
- Created fixed chronological partitions with 690 training, 180 validation,
  and 302 final test rows.
- Generated an audit table, four-row validation/test metric table, and a report
  documenting the task, split, score, exclusions, and limitations.
- Updated the root Day index with Day 08.

## 3. Tests and Experiment Results

The suite has **14 test cases** covering:

1. Real-source audit counts, alias normalization, and duplicate-ID removal.
2. Chronological date boundaries, reproducibility, and disjoint IDs.
3. Exclusion of identifiers, target, and post-outcome fields from features.
4. Training-only TF-IDF vocabulary, blank text, and unknown validation
   categories.
5. End-to-end outputs, model names, metrics, and limitations in the report.
6-8. Source preservation for collisions with each of the three output files.
9. Symlink output alias detection and source preservation.
10. CLI nonzero exit and source preservation on output collision.
11. Missing required input columns.
12. No usable labels/dates remaining.
13. A missing class in the final time window.
14. Problem statement and final-test boundary in the report.

The experiment results are:

| Model | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| Most-frequent baseline | 0.062 | 0.070 |
| TF-IDF logistic regression | 0.990 | 0.987 |

The generated description text repeats a small set of category-specific
templates across time. This explains the unusually high classifier score and
limits generalization to real free-text tickets; it is documented as a serious
dataset limitation rather than presented as production performance.

Command: `python -m pytest -q -W error`. The actual output is saved in
`logs/test_results.txt`; the CLI output is saved in `logs/workflow_output.txt`.

## 4. Bug or Challenge and Root Cause

The strongest model performed almost perfectly, which could be mistaken for
evidence of a robust classifier. Inspection of the deterministic data generator
showed that it reuses only 20 category-specific description templates. The
same text appears in future periods, making category prediction artificially
easy. The report records the score but clearly limits its interpretation.

## 5. Design Decision and Why

A chronological split was chosen over a random split because the intended
question is whether a model trained on past tickets can classify future tickets.
Fixed cutoffs make the experiment reproducible. Duplicate IDs are dropped before
the split so repeated ticket records cannot cross partitions. Macro-F1 is the
primary metric because it gives each of the five classes equal importance.

## 6. Personal Study Reflection

- **What I can explain without notes:** Review `docs/day08_viva_answers.md` and
  practise explaining the answers in your own words.
- **Study duration and topics learned:** _Record actual study time and learning
  in your own words._
- **Blocker and what I tried:** The workflow uses scikit-learn and the Day 06
  output-path guard; install from `requirements.txt` with neighboring project
  folders kept in the repository.
- **Tomorrow's plan:** Review the split/report, then continue with the next
  training module.
