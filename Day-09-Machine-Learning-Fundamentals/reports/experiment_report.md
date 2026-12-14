# Day 09 — Machine Learning Fundamentals

## Task

Train at least two suitable baseline models that predict one of five ticket
categories from intake information: `description`, `channel`, and `priority`.
Macro-F1 is the primary metric because all five classes matter equally.
Precision, recall, confusion matrices, and balanced accuracy provide supporting
evidence. This is a learning experiment, not an automated customer-impacting
decision system.

## Data and split

- Source rows: 1212; curated rows: 1172.
- Fixed train period: before 2025-08-01 (690 rows).
- Fixed validation period: 2025-08-01 to 2025-09-30 (180 rows).
- Fixed final test period: from 2025-10-01 (302 rows).
- The same ticket IDs and split boundaries are used for every model.
- The test split is not used for preprocessing fit, model fit, feature selection,
  or hyperparameter tuning.

## Baseline models

- **Most-frequent baseline:** a naïve `DummyClassifier` that always predicts the
  training-set majority class.
- **TF-IDF logistic regression:** a scikit-learn pipeline combining unigrams and
  bigrams from description text, one-hot channel and priority features, and
  balanced multiclass logistic regression.

Both models receive identical train/validation/test rows. The TF-IDF vocabulary
and categorical encoder are fitted only in a pipeline on training data.

## Aggregate results

| Model | Split | Precision (macro) | Recall (macro) | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|
| most_frequent_baseline | validation | 0.037 | 0.200 | 0.062 | 0.200 |
| most_frequent_baseline | test | 0.042 | 0.200 | 0.070 | 0.200 |
| tfidf_logistic_regression | validation | 0.990 | 0.990 | 0.990 | 0.990 |
| tfidf_logistic_regression | test | 0.987 | 0.987 | 0.987 | 0.987 |

## Final-test per-class results

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| most_frequent_baseline | Account | 0.000 | 0.000 | 0.000 | 61 |
| most_frequent_baseline | Billing | 0.000 | 0.000 | 0.000 | 63 |
| most_frequent_baseline | Product | 0.000 | 0.000 | 0.000 | 51 |
| most_frequent_baseline | Shipping | 0.212 | 1.000 | 0.350 | 64 |
| most_frequent_baseline | Technical | 0.000 | 0.000 | 0.000 | 63 |
| tfidf_logistic_regression | Account | 1.000 | 0.984 | 0.992 | 61 |
| tfidf_logistic_regression | Billing | 0.969 | 1.000 | 0.984 | 63 |
| tfidf_logistic_regression | Product | 1.000 | 1.000 | 1.000 | 51 |
| tfidf_logistic_regression | Shipping | 1.000 | 0.984 | 0.992 | 64 |
| tfidf_logistic_regression | Technical | 0.968 | 0.968 | 0.968 | 63 |

## Training-only cross-validation

Five-fold shuffled stratified cross-validation is fitted only on the training
period. It estimates stability before comparing the validation and final test
scores; it does not tune or refit on test data.

| Model | Folds | Mean macro-F1 | Std. macro-F1 |
|---|---:|---:|---:|
| most_frequent_baseline | 5 | 0.072 | 0.001 |
| tfidf_logistic_regression | 5 | 0.984 | 0.012 |

Precision is the fraction of tickets predicted into a class that truly belong
there. Recall is the fraction of true class members found by the model.
Macro-F1 is the unweighted mean of the five per-class F1 scores. Balanced
accuracy avoids rewarding success only on more frequent categories.

## Confusion and error analysis

`confusion_matrices.csv` contains all actual/predicted class combinations for
the validation and test periods. `misclassified_examples.csv` contains final-test
examples that each model predicted incorrectly, with ticket ID, actual category,
predicted category, description, channel, and priority. Inspect false positives
and false negatives before choosing a model.

## Model choice

The evidence-based final choice is `tfidf_logistic_regression` (test macro-F1=0.987). Choose the model with a consistently higher validation and test macro-F1 relative
to the naïve baseline, with no test-set tuning. The result should be reported
as evidence for this generated dataset only. If the majority baseline and stronger
model differ in per-class recall, account for which routing errors are more costly.

## Limitations

The Day 01 generator repeats category-specific description templates. Duplicate
text can therefore make even a simple text model look unusually strong. The
dataset is suitable for a controlled baseline exercise, not a claim of
production generalization. Fixed cutoffs are specific to this 2025 sample.
