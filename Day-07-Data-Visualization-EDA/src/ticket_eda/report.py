"""Evidence-backed findings and caveats for the generated EDA report."""

from __future__ import annotations

import pandas as pd

from ticket_eda.profile import DataProfile, numeric_stat


def build_report(
    raw_rows: int,
    rejected_rows: int,
    frame: pd.DataFrame,
    profile: DataProfile,
) -> str:
    """Create a concise Markdown report with observations separated from claims."""
    rows = len(frame)
    rejection_rate = (rejected_rows / raw_rows * 100) if raw_rows else 0.0
    category_counts = profile.categorical_counts.query("field == 'category'")
    if category_counts.empty or not rows:
        top_category = "none"
        top_count = 0
    else:
        top = category_counts.sort_values(
            ["tickets", "value"], ascending=[False, True], kind="stable"
        ).iloc[0]
        top_category = str(top["value"])
        top_count = int(top["tickets"])

    hours_count = int(numeric_stat(profile, "resolution_time_hours", "count") or 0)
    hours_mean = numeric_stat(profile, "resolution_time_hours", "mean")
    hours_median = numeric_stat(profile, "resolution_time_hours", "median")
    hours_min = numeric_stat(profile, "resolution_time_hours", "min")
    hours_max = numeric_stat(profile, "resolution_time_hours", "max")
    hours_outliers = int(numeric_stat(profile, "resolution_time_hours", "iqr_outliers") or 0)
    rating_count = int(numeric_stat(profile, "customer_rating", "count") or 0)
    rating_mean = numeric_stat(profile, "customer_rating", "mean")
    rating_median = numeric_stat(profile, "customer_rating", "median")
    missing_hours = int(frame["resolution_time_hours"].isna().sum())
    missing_ratings = int(frame["customer_rating"].isna().sum())

    pairs = frame.dropna(subset=["resolution_time_hours", "customer_rating"])
    if len(pairs) >= 2:
        correlation = pairs["resolution_time_hours"].corr(pairs["customer_rating"])
        association = (
            f"Pearson r = {correlation:.2f}"
            if pd.notna(correlation)
            else "Pearson r is undefined because one variable is constant"
        )
    else:
        association = "Pearson correlation is not reported (fewer than two complete pairs)"

    missing_hours_open = int(
        (
            frame["resolution_time_hours"].isna()
            & frame["status"].eq("open")
        ).sum()
    )

    return f"""# Day 07 — Ticket Exploratory Data Analysis

## Dataset and method

- Source records read: **{raw_rows}**; rejected by the Day 06 validation pipeline: **{rejected_rows}** ({rejection_rate:.1f}%).
- Analysis population: **{rows} valid tickets** only. The Day 06 cleaning rules were reused; this report does not re-clean or impute values.
- Numeric summaries exclude missing values. The IQR rule flags values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR; it is a screening heuristic, not a deletion rule.
- The scatter plot and correlation use pairwise-complete records (**n={len(pairs)}**); association is not evidence of causation.

## Data profile

See `column_profile.csv`, `missingness.csv`, `numeric_summary.csv` and `categorical_counts.csv` for column types, missingness, unique counts, descriptive statistics and frequency tables.

| Measure | Observed value |
|---|---:|
| Valid tickets | {rows} |
| Rejected source rows | {rejected_rows} / {raw_rows} |
| Tickets with recorded resolution time | {hours_count} |
| Tickets with recorded rating | {rating_count} |

## Findings

1. **Category mix.** `{top_category}` is the most frequent category with {top_count} of {rows} valid tickets. See `figures/category_counts.png` and `categorical_counts.csv`. This describes this small sample, not the broader customer population.
2. **Resolution-time distribution.** {hours_count} recorded values have mean {hours_mean if hours_mean is not None else 'n/a'} h and median {hours_median if hours_median is not None else 'n/a'} h; observed range {hours_min if hours_min is not None else 'n/a'}–{hours_max if hours_max is not None else 'n/a'} h. See `figures/resolution_distribution.png`. Missing times are excluded, so these statistics describe only tickets with a recorded resolution time.
3. **Rating distribution.** {rating_count} of {rows} tickets have ratings; the mean is {rating_mean if rating_mean is not None else 'n/a'} and median {rating_median if rating_median is not None else 'n/a'}. See `figures/rating_distribution.png`. The number of responses is small and may not represent all customers.
4. **Missingness.** {missing_hours} valid tickets lack resolution time and {missing_ratings} lack a rating. {missing_hours_open} of the tickets with missing resolution time have status `open`; see `figures/missingness.png`. This pattern may reflect workflow or collection practices, but the small count does not establish why values are missing.
5. **Relationship view.** For {len(pairs)} complete pairs, resolution time and customer rating have {association}. See `figures/hours_vs_rating.png`. This is a descriptive association only; the tiny sample, selected valid rows and possible confounders prevent causal or population-level conclusions.
6. **Outlier screening.** The IQR rule flags {hours_outliers} resolution-time outlier(s) among {hours_count} recorded values. See `figures/resolution_by_category.png` and `numeric_summary.csv`. With so few observations, the result is sensitive to individual tickets and is not a reason to discard a value.

## Limitations

- Only {rows} valid rows remain from {raw_rows} source records; rejected rows and the validation rules affect what is represented.
- The sample is too small for stable inference or reliable generalization. Category-level box plots can contain only one or two observations.
- Missing resolution times and ratings may be systematic; complete-case statistics and correlation can be biased.
- A correlation or visual pattern cannot show that one field causes another. Ticket priority, issue type, customer mix and handling workflow may confound any observed relationship.
"""
