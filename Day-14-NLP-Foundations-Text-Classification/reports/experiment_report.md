# Day 14 — NLP Foundations & Text Classification

## Task and data split

Predict one of five canonical ticket categories from the description text
alone. The source contains 1212 rows; 1172 remain after
the Day 09 ID, label, and date validation workflow. The same chronological
partitions are retained: train before 2025-08-01 (690 rows),
validation from 2025-08-01 through 2025-09-30 (180 rows),
and test from 2025-10-01 (302 rows). There is no random row
reshuffle. Validation chooses the model; the final test split is evaluated
once, only for the selected model.

The original dataset-generation and preprocessing audit remains in
`data_quality_audit.csv`. This run uses only `description`; it deliberately
does not use channel, priority, IDs, dates, or other metadata as model input.

## Text audit and label quality

| Scope | Rows | Blank descriptions | Unique nonblank text | Repeated templates | Templates with conflicting labels | Rows in conflicting templates |
|---|---:|---:|---:|---:|---:|---:|
| all_curated | 1172 | 16 | 20 | 20 | 5 | 322 |
| train | 690 | 10 | 20 | 20 | 4 | 154 |
| validation | 180 | 2 | 20 | 20 | 0 | 0 |
| test | 302 | 4 | 20 | 20 | 1 | 19 |

### Category counts by split

| Split | Category | Tickets |
|---|---|---:|
| train | Shipping | 152 |
| train | Account | 146 |
| train | Billing | 137 |
| train | Technical | 133 |
| train | Product | 122 |
| validation | Technical | 45 |
| validation | Billing | 36 |
| validation | Account | 36 |
| validation | Shipping | 33 |
| validation | Product | 30 |
| test | Shipping | 64 |
| test | Billing | 63 |
| test | Technical | 63 |
| test | Account | 61 |
| test | Product | 51 |

Empty strings are retained as empty input; they carry no lexical information
and are not replaced with category-specific text. Repeated descriptions are
not deduplicated because each row is a separate ticket. This summary surfaces
repeated exact text whose recorded labels disagree; the labels are not
silently repaired.

### Repeated-description examples

| Exact description | Category counts | Rows |
|---|---|---:|
| 'Password reset link has expired.' | Account=75; Technical=1 | 76 |
| 'Application crashes during startup.' | Technical=70 | 70 |
| 'Documentation is difficult to follow.' | Product=67; Technical=1 | 68 |
| 'Package arrived damaged.' | Shipping=64; Technical=1 | 65 |
| 'Discount did not apply.' | Billing=63; Technical=1 | 64 |
| 'Tracking status has not changed.' | Shipping=64 | 64 |
| 'Wrong item was delivered.' | Shipping=64 | 64 |
| 'Login endpoint returns an error.' | Technical=60 | 60 |

### Conflicting-label examples

| Exact description | Category counts | Rows |
|---|---|---:|
| 'Password reset link has expired.' | Account=75; Technical=1 | 76 |
| 'Documentation is difficult to follow.' | Product=67; Technical=1 | 68 |
| 'Package arrived damaged.' | Shipping=64; Technical=1 | 65 |
| 'Discount did not apply.' | Billing=63; Technical=1 | 64 |
| 'Customer requests a missing feature.' | Product=48; Technical=1 | 49 |

Full repeated groups, including ticket IDs and label counts, are in
`repeated_descriptions.csv`. Conflicting labels may represent ambiguous text,
generator template reuse, or label noise; this dataset alone cannot identify
the cause. No test label or text was changed after inspection.

## Preprocessing and vectorization decisions

- Leading/trailing whitespace is stripped by the shared data preparation.
- The vectorizers lowercase text and use the explicit token pattern
  `(?u)\b\w\w+\b`; punctuation is token boundaries and one-character
  tokens are excluded.
- No stop-word list, stemming, lemmatization, accent stripping, or custom
  normalization is applied. Aggressive normalization can erase negation,
  product identifiers, or short domain terms.
- Count BoW, unigram TF-IDF, and unigram-plus-bigram TF-IDF are compared with
  the same class-balanced logistic regression settings.
- Every vectorizer is inside a scikit-learn `Pipeline`. The vocabulary and
  IDF weights are learned only when each training fold or the full training
  partition is fitted; validation/test strings cannot add vocabulary terms.

The sparse-vector examples below use one nonblank training ticket; full sparse
matrices are not densified or saved.

| Representation | Training ticket | Vector shape | Nonzero values | Largest nonzero terms and weights |
|---|---|---:|---:|---|
| bow_unigram_logistic | T000198 | 1 x 79 | 4 | `[{'term': 'total', 'weight': 1.0}, {'term': 'is', 'weight': 1.0}, {'term': 'invoice', 'weight': 1.0}, {'term': 'incorrect', 'weight': 1.0}]` |
| tfidf_unigram_logistic | T000198 | 1 x 79 | 4 | `[{'term': 'total', 'weight': 0.5408053633493441}, {'term': 'invoice', 'weight': 0.5408053633493441}, {'term': 'incorrect', 'weight': 0.5408053633493441}, {'term': 'is', 'weight': 0.350126658393433}]` |
| tfidf_unigram_bigram_logistic | T000198 | 1 x 151 | 7 | `[{'term': 'total is', 'weight': 0.39469468080872416}, {'term': 'total', 'weight': 0.39469468080872416}, {'term': 'is incorrect', 'weight': 0.39469468080872416}, {'term': 'invoice total', 'weight': 0.39469468080872416}, {'term': 'invoice', 'weight': 0.39469468080872416}, {'term': 'incorrect', 'weight': 0.39469468080872416}, {'term': 'is', 'weight': 0.2555320990556682}]` |

## Hypotheses and validation results

The majority baseline measures the no-text reference. Unigram counts are the
simplest lexical model; TF-IDF may emphasize less-common terms; bigrams may
retain short phrase context. These are comparisons, not assumed outcomes.

| Model | Macro precision | Macro recall | Validation macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| most_frequent_baseline | 0.037 | 0.200 | 0.062 | 0.200 |
| bow_unigram_logistic | 0.995 | 0.996 | 0.995 | 0.996 |
| tfidf_unigram_logistic | 0.996 | 0.994 | 0.995 | 0.994 |
| tfidf_unigram_bigram_logistic | 0.996 | 0.994 | 0.995 | 0.994 |

## Training-only cross-validation

Five-fold stratified cross-validation runs on the training period only. Each
fold fits its own full pipeline and vocabulary. CV is a stability diagnostic,
not the source of the final model choice.

| Model | Folds | Mean macro-F1 | SD |
|---|---:|---:|---:|
| most_frequent_baseline | 5 | 0.072 | 0.001 |
| bow_unigram_logistic | 5 | 0.987 | 0.005 |
| tfidf_unigram_logistic | 5 | 0.981 | 0.010 |
| tfidf_unigram_bigram_logistic | 5 | 0.981 | 0.010 |

## Model selection and final test evaluation

`bow_unigram_logistic` was selected using validation macro-F1 (Bag of Words counts, score 0.995); the most-frequent baseline scored 0.062. Ties are resolved by validation balanced accuracy and then model
name in lexical order. The selected model's test macro-F1 was
**0.984**, macro precision **0.985**,
macro recall **0.984**, and balanced accuracy
**0.984**. Test metrics did not influence
the choice.

### Selected model final-test per-class metrics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Account | 1.000 | 0.984 | 0.992 | 61 |
| Billing | 0.926 | 1.000 | 0.962 | 63 |
| Product | 1.000 | 1.000 | 1.000 | 51 |
| Shipping | 1.000 | 0.984 | 0.992 | 64 |
| Technical | 1.000 | 0.952 | 0.976 | 63 |

## Misclassified examples

`confusion_matrices.csv` records validation confusions for every candidate
and test confusions for the selected pipeline only. `misclassified_examples.csv`
contains its test errors with ticket ID, actual/predicted label, description,
and a blank-text flag.

`bow_unigram_logistic` made 5 errors out of 302 test rows. Confusions: Account -> Billing: 1; Shipping -> Billing: 1; Technical -> Billing: 3. 4 errors had blank descriptions. Examples: T000853 (Account -> Billing; blank text); T000285 (Technical -> Billing; blank text); T001137 (Shipping -> Billing; blank text); T000906 (Technical -> Billing; 'Discount did not apply.'); T000214 (Technical -> Billing; blank text).

These are post-selection test examples. Their patterns are descriptive only:
they are not used to modify labels, vocabulary, preprocessing, or the chosen
model. Blank descriptions cannot support lexical routing. Conflicting
description templates and label noise can make apparent performance
misleading.

## Reproducibility and limitations

The chronological split dates, model specs, vectorizer settings, random
seeds, dependency pins, raw/curated row counts, and per-class supports are
saved with the project. TF-IDF describes term frequency relative to document
frequency in the training corpus; it does not understand meaning or intent.
Stemming/lemmatization can conflate useful distinctions, while no stop-word
removal preserves negation but may keep low-value terms.

The synthetic generator repeats description templates across time and
categories. A chronological split therefore does not measure generalization
to unseen templates. In addition, repeated descriptions have conflicting
labels, so the data contains ambiguity/noise. The experiment is an
interpretable baseline exercise, not evidence of production routing accuracy.
Human review remains necessary.
