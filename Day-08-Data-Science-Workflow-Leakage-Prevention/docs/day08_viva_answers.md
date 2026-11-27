# Day 08 Technical Viva — Suggested Answers

Use these as study prompts and explain them in your own words.

## 1. What is target leakage?

Target leakage occurs when a feature contains information that would not be
available at the intended prediction time, or directly encodes the target. It
can make validation scores look excellent while failing in deployment. Here,
`assigned_team` is both decided after category identification and strongly
maps to the category, so it is excluded from intake-time predictions.

## 2. When would you use a time-based split?

Use a time-based split when deployment predicts future observations from past
data, such as assigning a category to newly arriving support tickets. It
preserves chronology and better represents production. A random split could
allow information from later periods into training and hide temporal drift.

## 3. Why keep a final test set untouched?

The final test set is a one-time estimate of generalization after decisions are
fixed. Repeatedly adjusting features or settings based on test results makes the
test part of model selection and creates optimistic bias. Training fits
preprocessing and the model; validation can guide choices; the final test is
reserved for the final evaluation.

## 4. Why can accuracy be misleading on imbalanced classes?

Accuracy counts every row equally and can be high when a classifier predicts
only the majority class. Macro-F1 calculates each class's F1 independently and
then averages them, making poor minority-class performance visible. Balanced
accuracy similarly averages recall across classes.
