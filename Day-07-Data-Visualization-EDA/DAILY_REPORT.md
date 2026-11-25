# Daily Report — Day 07

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 07 — Data Visualization & Exploratory Data Analysis |
| **Developer** | Lakshit (HALCER) |
| **Status** | Implementation complete; review findings and personal study reflection |
| **Test result** | See `logs/test_results.txt` |

## 1. Topics Applied

| Topic | Application |
|---|---|
| Matplotlib | Figure/axes layout, titles, axis labels, units, count scales and saved PNGs |
| Seaborn | Category/rating bars, histogram, box/strip plot, scatter and missingness plot |
| Exploratory analysis | Schema, uniqueness, missingness, numeric summaries, IQR screening and pairwise analysis |
| Communication | Every finding references a report statistic or figure and includes caveats |

## 2. Implementation Completed

- Built a reproducible CLI and analysis package that reuses the Day 06 cleaning pipeline.
- Produced five profile/frequency tables, six plots and a Markdown report from the validated ticket data.
- Documented that only valid rows are analyzed, missing numeric values are not imputed, and outliers are flagged rather than removed.
- Explicitly described correlation as an exploratory association, not causation.

## 3. Tests and Experiment Results

The repository contains **24 passing tests**:

| Test module | Cases covered |
|---|---|
| `tests/test_profile.py` — 4 | Schema/missingness/unique counts; numeric statistics and IQR outlier; fixed-order category and rating counts; empty-frame profile |
| `tests/test_analysis.py` — 20 | Six chart files; evidence and non-causal caveats; empty report; Day 06 integration; oversized rating and exponent overflow rejected; collisions against all 12 table/report/figure outputs; symlink collision; CLI success/failure and source hash preservation |

Command: `python -m pytest -q -W error`. Result: **24 passed** in `logs/test_results.txt`. The Day 06 sample produced 7 valid and 3 rejected rows. CLI output is saved in `logs/analysis_output.txt`; generated charts and tables are under `reports/`.

## 4. Bug or Challenge and Root Cause

The source has only 10 rows and 7 pass validation. A relationship chart or category box plot can look more conclusive than its sample supports. The analysis makes the complete-pair count visible and adds the individual points to box plots; the report limits its conclusions to descriptions of this sample. Review-inspired regressions also exercise oversized numeric values and every output/input path collision, including symlink aliases, to ensure the visual workflow preserves its source.

## 5. Design Decision and Why

Day 06 remains the single source of cleaning rules. Reusing its pipeline keeps the visual analysis consistent with previous daily work and keeps data preparation separate from plotting. The IQR rule is used to identify possible outliers for discussion, not as an automatic filter.

## 6. Personal Study Reflection

- **What I can explain without notes:** Review `docs/day07_viva_answers.md` and practise the four answers in your own words.
- **Study duration and topics learned:** _Record actual study time and learning in your own words._
- **Blocker and what I tried:** The module depends on the neighboring Day 06 package; install from `requirements.txt` while both project folders remain in the repository.
- **Tomorrow's plan:** Review the report and figures, then continue with the next module.
