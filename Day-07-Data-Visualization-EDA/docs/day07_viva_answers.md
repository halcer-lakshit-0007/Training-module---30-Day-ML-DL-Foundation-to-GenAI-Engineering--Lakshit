# Day 07 — Viva Answers

## 1. When is a box plot useful?

A box plot is a compact way to compare a numeric distribution across groups. It shows the median, quartiles, interquartile range and potential points beyond the usual 1.5×IQR whiskers. It is useful for spotting skew and unusual observations, but it hides sample size and distribution shape. For small groups, show the individual observations as well, as this module does.

## 2. Why can correlation be misleading?

Correlation describes a particular form of association, not cause and effect. A third variable can influence both fields, the relationship can be nonlinear, outliers can dominate it, and selection or missing data can change the observed coefficient. A coefficient computed from five complete ticket pairs is especially unstable and should not be generalized.

## 3. How can missingness itself contain information?

Missing values may be related to the process that records them. For example, resolution time may be absent more often for tickets still open, so missingness could indicate workflow state rather than random data loss. Compare missingness across relevant groups, report counts, and avoid assuming the pattern proves a cause.

## 4. How would you communicate an outlier to a non-technical stakeholder?

Describe the observed value and comparison group in plain language, state the rule used to flag it, and explain what is and is not known. Check whether it is a data-entry error or a genuine unusual case before changing anything. An outlier is a prompt for investigation, not automatically a bad value or a reason to remove it.
