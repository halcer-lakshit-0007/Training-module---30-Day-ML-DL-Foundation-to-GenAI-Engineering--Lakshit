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

## Input audit

| Check | Rows |
|---|---:|
| raw_rows | 1212 |
| blank_ticket_id_rows | 3 |
| repeated_ticket_id_rows | 12 |
| duplicate_valid_records_removed | 12 |
| missing_target_rows | 23 |
| unrecognized_target_rows | 0 |
| tech_alias_rows_normalized | 6 |
| invalid_created_at_rows | 4 |
| missing_description_rows | 17 |
| missing_channel_rows | 0 |
| missing_priority_rows | 0 |
| exact_duplicate_rows | 0 |
| retained_rows | 1172 |
| excluded_rows | 40 |

Rows with blank IDs, unsupported categories, or invalid dates are excluded.
For repeated IDs, the first row with a valid target and date is retained; an
invalid earlier record does not discard a later usable ticket. Individual
blank descriptions remain empty text vectors. If the complete training text
corpus is tokenless, the pipeline uses a sentinel to avoid empty vocabulary.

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
surface class-specific trade-offs. `training_per_class.csv` includes class
specific train behavior; `validation_confusion.csv` and
`validation_misclassified.csv` record validation error patterns.

The evaluation CSVs include accuracy, balanced accuracy, macro/weighted/micro
precision-recall-F1, log loss, multiclass Brier score, top-2 accuracy,
Matthews correlation coefficient, and macro one-vs-rest ROC-AUC where every
class is present. Per-class metrics also
include specificity and false-positive/false-negative rates. Undefined ROC-AUC
is reported as blank when a class is absent from an evaluation partition.
Macro averages weight every category equally; weighted averages follow class
support, while micro scores aggregate decisions. Balanced accuracy is the
mean recall over classes present in the evaluation partition; support fields
make absent classes visible. Log loss and Brier score assess probability predictions,
ROC-AUC measures one-vs-rest ranking, and MCC summarizes multiclass agreement.

## Selection and protected test evaluation

Selected only from validation evidence: **`weaker_regularization_c10`**. Candidates are
ranked by validation macro-F1, then balanced accuracy, then lower log loss;
the Day 09 reference is the final tie-break. No test
metrics or error examples are computed for unselected candidates. After
selection, the chosen pipeline is refitted on train plus validation, then
evaluated once on the held-out test period.

Final selected-model test results: macro-F1 **0.984**,
balanced accuracy **0.984**, accuracy
**0.983**. Per-class metrics and the confusion matrix
are saved in `final_test_metrics.csv` and `final_test_confusion.csv`.
Misclassified final-test tickets are saved to `final_test_misclassified.csv`.
Post-selection error review (not used for tuning): 5 of
302 test tickets were misclassified; 4 had blank
descriptions. The highest-confidence error was T000906: actual Technical, predicted Billing at probability 0.992.

## Interpretation and limitations

The selected setting tied the reference on validation macro-F1 (0.990) and balanced accuracy, but reduced log loss from 0.117 to 0.036 and Brier score from 0.021 to 0.009. It was selected by the prespecified probability-quality tie-break; this is not a macro-F1 improvement. For the selected model, the train-minus-validation
macro-F1 gap was -0.002; this does not show the usual pattern of a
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
