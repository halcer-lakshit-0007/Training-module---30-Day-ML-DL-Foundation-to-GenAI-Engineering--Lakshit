# Day 10 — Improving ML Model Performance

## Experiment protocol

The Day 09 TF-IDF logistic regression is the reference configuration. Each
candidate changes one factor at a time: class weighting, regularization strength
(`C`), or text n-gram range. All candidates use seed 42, identical temporal
partitions, and training-fitted preprocessing. The table records the exact
configuration and validation evidence for every run.

The chronological partitions contain 690 training, 180
validation, and 302 test rows. Training macro-F1 and validation macro-F1
are reported to diagnose fit. A large train-validation gap can indicate
overfitting; similarly low scores can indicate underfitting. This simple gap is
a diagnostic, not a formal learning curve.

## Controlled comparison

| Candidate | Changed factor | Train macro-F1 | Validation macro-F1 | Validation balanced accuracy | Train-validation gap |
|---|---|---:|---:|---:|---:|
| day09_reference_balanced_c1_bigram | reference | 0.985 | 0.990 | 0.990 | -0.005 |
| unweighted_classes | class_weight only | 0.985 | 0.990 | 0.990 | -0.005 |
| stronger_regularization_c0_1 | regularization C only | 0.984 | 0.990 | 0.990 | -0.006 |
| weaker_regularization_c10 | regularization C only | 0.988 | 0.990 | 0.990 | -0.002 |
| unigrams_only | text n-gram range only | 0.985 | 0.990 | 0.990 | -0.005 |

Per-class validation precision, recall, F1, and support for every candidate are
in `validation_per_class.csv`. Macro-F1 is the selection metric because the
five categories matter equally; balanced accuracy and per-class recall help
surface class-specific trade-offs.

## Selection and protected test evaluation

Selected only from validation evidence: **`day09_reference_balanced_c1_bigram`**. The Day 09
reference configuration is retained on an exact validation-score tie. No test
metrics or error examples are computed for unselected candidates. After
selection, the chosen pipeline is refitted on train plus validation, then
evaluated once on the held-out test period.

Final selected-model test results: macro-F1 **0.987**,
balanced accuracy **0.987**, accuracy
**0.987**. Per-class metrics and the confusion matrix
are saved in `final_test_metrics.csv` and `final_test_confusion.csv`.
Misclassified final-test tickets are saved to `final_test_misclassified.csv`.

## Interpretation and limitations

No tested change improved validation macro-F1 over the Day 09 reference; the reference remains selected. For the selected model, the train-minus-validation
macro-F1 gap was -0.005; this does not show the usual pattern of a
large training score substantially exceeding validation performance.

An experiment counts as an improvement only if validation evidence supports it;
test results are a one-time estimate of the already selected model. A lower
accuracy model may still be preferable if it improves macro-F1 or recall for a
rare or costly class. Report both the benefit and trade-off; do not claim a
change helped when its validation result does not improve.

The underlying Day 01 data is synthetic and repeats category-specific ticket
templates, so these results do not establish real-world generalization. The
fixed 2025 time boundaries and chosen hyperparameters are specific to this
exercise. No resampling is used; class weights change the training loss and
may improve minority-class recall while reducing precision elsewhere.
