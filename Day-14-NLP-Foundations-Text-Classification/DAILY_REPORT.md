# Daily Report — Day 14

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 14 — NLP Foundations & Text Classification |
| **Status** | Experiment, reports, and regression tests completed |

## Topics learned

- Bag-of-Words stores token counts; TF-IDF adjusts token weights by corpus
  frequency; n-grams preserve short local word sequences.
- Vocabulary and IDF values must be learned inside the training pipeline.
- Macro-F1 and per-class metrics help reveal weak categories under class
  imbalance.
- Repeated text with conflicting labels can indicate ambiguity or label noise.

## What I can explain without notes

Why normalization can remove negation, what TF-IDF weights, how Pipelines
prevent vocabulary leakage, and why label noise complicates errors and scores.
See [`docs/day14_viva_answers.md`](docs/day14_viva_answers.md).

## Implementation completed

- Reused the Day 09 data validation and chronological split.
- Compared a majority baseline, unigram count features, unigram TF-IDF, and
  unigram/bigram TF-IDF with a shared class-balanced classifier.
- Added text audits for blank inputs, exact duplicates, conflicting labels,
  feature vector examples, per-class results, and selected-model errors.
- Documented why no stop-word removal, stemming, or lemmatization was applied.

## Tests and experiment results

Warnings-as-errors test output is saved in `logs/test_results.txt`; actual
CLI output is in `logs/experiment_output.txt`. Detailed evidence is in
`reports/`.

| Model | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| Majority baseline | 0.062 | Not evaluated |
| Bag of Words unigrams | 0.995 | 0.984 |
| TF-IDF unigrams | 0.995 | Not evaluated |
| TF-IDF unigrams + bigrams | 0.995 | Not evaluated |

Only the validation-selected model is evaluated on test. The report inspects
its misclassified examples after that evaluation; those errors do not change
labels or model selection. Bag-of-Words was selected; it made 5 test errors,
4 with blank descriptions. The highly repeated synthetic templates and
conflicting labels limit real-world interpretation.

## One bug or challenge and root cause

Repeated synthetic descriptions can appear under multiple categories. Text
alone cannot distinguish identical strings with contradictory labels. The
project audits these conflicting templates and leaves source labels intact
instead of changing test data to improve a score.

A second issue found during report review was that the tie-break implementation
selected model names in reverse lexical order despite documenting ascending
lexical order. Selection now sorts by validation macro-F1 descending, balanced
accuracy descending, and model name ascending, with a regression test.

## One design decision and why

All vectorizers remain inside full Pipelines and fit only on training data.
This keeps feature vocabulary and TF-IDF statistics out of validation and
test fitting and makes the cross-validation procedure leakage-aware.

## Blocker and what I tried

The available support-ticket data is synthetic and repeats templates. I kept
the curriculum's chronological split for comparability and documented that
it does not measure unseen-template generalization.

## Tomorrow's plan

Continue the 30-day curriculum with the next assigned module.
