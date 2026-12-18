"""Fixed, predeclared text-representation comparisons."""

from dataclasses import dataclass
from typing import Optional, Tuple

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


@dataclass(frozen=True)
class ModelSpec:
    name: str
    representation: str
    ngram_range: Optional[Tuple[int, int]]
    hypothesis: str


MODEL_SPECS = (
    ModelSpec(
        "most_frequent_baseline",
        "majority class",
        None,
        "A no-text baseline establishes how much class imbalance alone can achieve.",
    ),
    ModelSpec(
        "bow_unigram_logistic",
        "Bag of Words counts",
        (1, 1),
        "Unigram counts should provide a simple lexical baseline.",
    ),
    ModelSpec(
        "tfidf_unigram_logistic",
        "Unigram TF-IDF",
        (1, 1),
        "TF-IDF may downweight common terms and emphasize terms more specific to a ticket.",
    ),
    ModelSpec(
        "tfidf_unigram_bigram_logistic",
        "Unigram + bigram TF-IDF",
        (1, 2),
        "Bigrams may preserve short phrases that unigram features cannot distinguish.",
    ),
)

RANDOM_STATE = 42
CV_FOLDS = 5


def build_vectorizer(spec: ModelSpec):
    if spec.name == "bow_unigram_logistic":
        return CountVectorizer(
            lowercase=True,
            ngram_range=spec.ngram_range,
            token_pattern=r"(?u)\b\w\w+\b",
            stop_words=None,
            strip_accents=None,
        )
    if spec.name in {
        "tfidf_unigram_logistic",
        "tfidf_unigram_bigram_logistic",
    }:
        return TfidfVectorizer(
            lowercase=True,
            ngram_range=spec.ngram_range,
            token_pattern=r"(?u)\b\w\w+\b",
            stop_words=None,
            strip_accents=None,
            sublinear_tf=False,
        )
    raise ValueError(f"{spec.name} does not have a text vectorizer")
