# Data Visualization & Exploratory Data Analysis — Day 07

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 07 — Data Visualization & Exploratory Data Analysis |
| **Status** | Reproducible script, report and figures generated; see `logs/` |
| **Input** | Day 06 raw ticket CSV, validated through Day 06's pipeline |

## 1. Purpose and acceptance criteria

This module profiles the ticket data, generates six labeled charts and writes a findings report. It uses Day 06's cleaning pipeline rather than implementing a second set of validation rules.

| Requirement | Implementation | Evidence |
|---|---|---|
| Profile schema, row counts, missingness, unique values and basic statistics | `build_profile` emits column, missingness, numeric and frequency tables | `reports/*.csv`; `tests/test_profile.py` |
| At least four useful plots | Category counts, resolution-time and rating distributions, category box/strip plot, rating/time scatter, missingness | `reports/figures/*.png`; `tests/test_analysis.py` |
| Evidence-backed observations | Report calculations are generated from the same profile tables and cleaned frame as the plots | `reports/eda_report.md` |
| No causal overclaim | Relationship analysis is described as exploratory association, with complete-pair n and caveats | `report.py`; report tests |
| Discuss limitations and outliers | IQR screening reported without dropping observations; sample size and missingness limitations included | Report; `numeric_summary.csv` |
| Reproducible | CLI defaults, relative input, pinned dependencies, saved tables/figures and tests | Setup and run steps below |
| Preserve the source input | Every report, table and figure destination is checked against the source before writing, including filesystem aliases | `analysis.py`; collision regression tests |

## 2. Project structure

```text
Day-07-Data-Visualization-EDA/
├── src/ticket_eda/
│   ├── profile.py       schema, missingness, numeric and frequency tables
│   ├── charts.py        six labeled Matplotlib/Seaborn figures
│   ├── report.py        computed observations and caveats
│   ├── analysis.py      orchestration; reuses Day 06 validation
│   └── cli.py           command-line interface
├── reports/             generated report, tables and figures
├── logs/                test and CLI output
├── docs/day07_viva_answers.md
└── tests/
```

## 3. Setup

Requires Python 3.9+. Run commands from this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

`requirements.txt` installs `ticket_wrangling` from the neighboring Day 06 project, plus pinned Pandas, Matplotlib, Seaborn and pytest versions. The Day 06 folder must remain alongside this folder in the repository.

## 4. Run

```bash
python -m ticket_eda
```

By default, the script reads `../Day-06-Pandas-Data-Wrangling/data/raw/tickets.csv` and writes to `reports/`. To use another CSV or output directory:

```bash
python -m ticket_eda path/to/tickets.csv --output-dir path/to/reports
```

The report output contains:

- `eda_report.md` — dataset scope, six evidence-linked observations and limitations
- `column_profile.csv` — dtypes, non-null, missing, missing percentage and unique counts
- `missingness.csv` — null counts and percentages
- `numeric_summary.csv` — count, mean, median, standard deviation, quartiles, range and IQR outlier count
- `categorical_counts.csv` and `rating_distribution.csv`
- `figures/category_counts.png`, `resolution_distribution.png`, `rating_distribution.png`, `resolution_by_category.png`, `hours_vs_rating.png`, `missingness.png`

Expected input/schema errors are printed to stderr with exit code 2.

## 5. Data and analysis assumptions

- The Day 06 pipeline reads and validates the source CSV; only its valid, cleaned tickets enter the EDA. For the supplied sample, 10 source rows yield 7 valid and 3 rejected rows.
- Missing resolution times and ratings remain missing. Numeric statistics use observed values only; no imputation is performed.
- Categories, priorities and statuses use the canonical Day 06 order. The category `unknown` is retained as an explicit category.
- IQR outliers are values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR. This flags observations for inspection; it does not delete them.
- Standard deviation is the Pandas sample standard deviation (`ddof=1`); it is left missing when fewer than two observations exist.
- Pearson correlation uses only rows with both resolution time and customer rating. It describes association in the observed sample, not causation.
- Before writing, all generated table, report and figure paths are checked against the resolved input path and existing filesystem aliases. A collision stops the run before any output is written.

## 6. Findings and limitations

The supplied sample is intentionally small. Seven valid records (and five complete resolution-time/rating pairs) are insufficient for reliable population-level claims. The generated report states each observation with its sample size and a limitation. Missingness may be associated with ticket workflow; the observed pattern is not proof of why data is absent. See [`reports/eda_report.md`](reports/eda_report.md) after running the analysis.

## 7. Test

```bash
python -m pytest -q -W error
```

Saved test output: `logs/test_results.txt`. Tests verify profile values and dtypes, IQR detection, fixed frequency tables, figure files, report caveats, oversized numeric rejection through Day 06, every report/output collision (including symlink aliases), source-byte preservation, CLI failure behavior and the Day 06 integration result.
