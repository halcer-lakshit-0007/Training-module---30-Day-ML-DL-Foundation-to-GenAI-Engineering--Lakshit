# NLP Foundations & Text Classification — Day 14

| Field | Value |
|---|---|
| **Programme** | 30-Day ML/DL Foundation to GenAI Engineering |
| **Module** | Day 14 — NLP Foundations & Text Classification |
| **Task** | Compare text-only classical ticket-category baselines |
| **Primary metric** | Validation macro-F1 |

## What this project does

This project reuses the Day 09 source validation and fixed chronological
train/validation/test partitions, but predicts ticket categories from
`description` text only. It compares a most-frequent reference, unigram
Bag-of-Words counts, unigram TF-IDF, and unigram-plus-bigram TF-IDF with
class-balanced logistic regression. A comparison is selected using validation
macro-F1 and then evaluated once on test.

Preprocessing and classification are kept in scikit-learn Pipelines. Every
cross-validation fold fits its own vocabulary and IDF weights; validation and
test text do not influence vectorizer fitting. The project audits empty text,
repeated descriptions, repeated templates with conflicting labels, class
counts, sparse feature examples, and selected-model test errors.

## Setup

Run from this directory. The editable Day 09 dependency reuses the shared
synthetic ticket validation and chronological split.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run and test

```bash
python -m day14_nlp
python -m pytest -q -W error
```

To supply a different compatible ticket CSV or output directory:

```bash
python -m day14_nlp path/to/tickets.csv --output-dir path/to/reports
```

The default input is the Day 01 synthetic dataset. The run writes data and
text-quality audits, class counts, repeated-description groups, validation
and selected-test metrics, confusion matrices, training-only CV scores,
example sparse vectors, test errors, and a generated report under `reports/`.

## Preprocessing choices

- Whitespace is trimmed during shared input preparation.
- Vectorizers lowercase text and use the explicit two-or-more-character word
  token pattern `(?u)\b\w\w+\b`.
- Stop words are not removed; terms such as "not" can carry category meaning.
- Stemming, lemmatization, accent stripping, and custom normalization are not
  used. Aggressive normalization can erase negation, identifiers, or useful
  distinctions.
- Bag-of-Words counts, unigram TF-IDF, and unigram/bigram TF-IDF use the same
  logistic-regression settings to make the representation comparison clearer.

## Evaluation and error review

Macro-F1 is primary because each of the five categories should matter equally.
Per-class precision, recall, F1, support, balanced accuracy, confusion
matrices, and CV variability are also recorded. Five-fold stratified
cross-validation is run on training rows only. Model selection uses
validation macro-F1; test metrics and selected-model errors are produced only
after selection.

Exact repeated descriptions are not dropped: they represent separate tickets.
Groups with multiple recorded categories are reported as potential ambiguity
or label noise, not silently relabeled. Blank descriptions stay blank and
provide no lexical evidence.

## Limitations

The synthetic data generator repeats description templates across categories
and time. A chronological split therefore does not measure generalization to
unseen descriptions, and conflicting labels make some examples intrinsically
ambiguous from text alone. The result is a reproducible baseline exercise,
not evidence of production routing performance. A future generalization
evaluation could hold out whole description templates, but must be reported
separately from this fixed chronological benchmark.

See [the generated experiment report](reports/experiment_report.md) and
[the Day 14 technical viva](docs/day14_viva_answers.md).
