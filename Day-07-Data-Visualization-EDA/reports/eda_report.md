# Day 07 — Ticket Exploratory Data Analysis

## Dataset and method

- Source records read: **10**; rejected by the Day 06 validation pipeline: **3** (30.0%).
- Analysis population: **7 valid tickets** only. The Day 06 cleaning rules were reused; this report does not re-clean or impute values.
- Numeric summaries exclude missing values. The IQR rule flags values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR; it is a screening heuristic, not a deletion rule.
- The scatter plot and correlation use pairwise-complete records (**n=5**); association is not evidence of causation.

## Data profile

See `column_profile.csv`, `missingness.csv`, `numeric_summary.csv` and `categorical_counts.csv` for column types, missingness, unique counts, descriptive statistics and frequency tables.

| Measure | Observed value |
|---|---:|
| Valid tickets | 7 |
| Rejected source rows | 3 / 10 |
| Tickets with recorded resolution time | 5 |
| Tickets with recorded rating | 6 |

## Findings

1. **Category mix.** `technical` is the most frequent category with 3 of 7 valid tickets. See `figures/category_counts.png` and `categorical_counts.csv`. This describes this small sample, not the broader customer population.
2. **Resolution-time distribution.** 5 recorded values have mean 3.8 h and median 3.0 h; observed range 1.5–8.0 h. See `figures/resolution_distribution.png`. Missing times are excluded, so these statistics describe only tickets with a recorded resolution time.
3. **Rating distribution.** 6 of 7 tickets have ratings; the mean is 3.83 and median 4.0. See `figures/rating_distribution.png`. The number of responses is small and may not represent all customers.
4. **Missingness.** 2 valid tickets lack resolution time and 1 lack a rating. 2 of the tickets with missing resolution time have status `open`; see `figures/missingness.png`. This pattern may reflect workflow or collection practices, but the small count does not establish why values are missing.
5. **Relationship view.** For 5 complete pairs, resolution time and customer rating have Pearson r = 0.20. See `figures/hours_vs_rating.png`. This is a descriptive association only; the tiny sample, selected valid rows and possible confounders prevent causal or population-level conclusions.
6. **Outlier screening.** The IQR rule flags 0 resolution-time outlier(s) among 5 recorded values. See `figures/resolution_by_category.png` and `numeric_summary.csv`. With so few observations, the result is sensitive to individual tickets and is not a reason to discard a value.

## Limitations

- Only 7 valid rows remain from 10 source records; rejected rows and the validation rules affect what is represented.
- The sample is too small for stable inference or reliable generalization. Category-level box plots can contain only one or two observations.
- Missing resolution times and ratings may be systematic; complete-case statistics and correlation can be biased.
- A correlation or visual pattern cannot show that one field causes another. Ticket priority, issue type, customer mix and handling workflow may confound any observed relationship.
