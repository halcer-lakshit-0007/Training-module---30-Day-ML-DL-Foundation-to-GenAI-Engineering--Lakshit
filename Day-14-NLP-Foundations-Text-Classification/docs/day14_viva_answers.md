# Day 14 technical viva

## 1. Why can aggressive text normalization hurt?

It can remove meaning-bearing distinctions. Removing stop words can erase
negation (for example, "did not arrive"); stemming or lemmatization can
conflate words whose forms differ in a useful way; punctuation and short
tokens can carry product IDs or domain meaning. Normalize only what the task
and data justify, and compare choices using training-only validation.

## 2. What does TF-IDF emphasize?

Term frequency represents how often a term appears in a document. Inverse
document frequency downweights terms that occur in many documents and gives
relatively more weight to terms that are rarer across the fitted corpus.
TF-IDF is a weighted lexical representation, not an understanding of
semantics or intent.

## 3. Why use a pipeline for vectorization and classification?

A pipeline fits the vectorizer and classifier together inside the training
workflow. During cross-validation each fold learns its own vocabulary and IDF
statistics from that fold's training partition. This prevents validation or
test vocabulary/statistics from leaking into model fitting and makes
preprocessing and prediction a single reproducible operation.

## 4. How does label noise affect evaluation?

If identical or ambiguous text has different recorded labels, a text-only
model cannot reliably satisfy all labels. Apparent errors may reflect
annotation disagreement or missing context rather than a model defect.
Noise can cap measured scores and distort comparisons. Audit examples,
preserve the original labels unless an approved review process changes them,
and report the uncertainty rather than silently correcting test cases.

## Text representation

Bag of Words stores token counts and ignores word order. Unigram TF-IDF
reweights those tokens based on corpus frequency. Bigrams add adjacent
two-token features and can preserve short phrases, at the cost of a larger
sparse vocabulary. Sparse matrices store only nonzero values, which is much
more memory-efficient than dense vectors for text.
