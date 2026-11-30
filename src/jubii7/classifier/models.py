"""Candidate models as small, interchangeable specs.

Liskov substitution: every ModelSpec.build() returns an unfitted scikit-learn Pipeline
that supports fit / predict / predict_proba. Training, evaluation and the API work with
any spec without knowing which one it is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from jubii7.classifier import SEED
from jubii7.text import preprocess


@dataclass(frozen=True)
class ModelSpec(ABC):
    """A named, reproducible model configuration."""

    name: str
    analyzer: str = "word"
    ngram_range: tuple[int, int] = (1, 2)

    def vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            preprocessor=preprocess,
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
        )

    def build(self) -> Pipeline:
        return Pipeline([("tfidf", self.vectorizer()), ("clf", self.classifier())])

    @abstractmethod
    def classifier(self) -> Any:
        """The estimator after TF-IDF. Must support predict_proba."""

    def params(self) -> dict[str, object]:
        """Flat parameters for experiment tracking."""
        return {"model": self.name, "analyzer": self.analyzer, "ngram_range": str(self.ngram_range)}


@dataclass(frozen=True)
class LogRegSpec(ModelSpec):
    """TF-IDF + logistic regression. C is the inverse regularisation strength."""

    C: float = 10.0

    def classifier(self) -> LogisticRegression:
        return LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced", random_state=SEED)

    def params(self) -> dict[str, object]:
        return {**super().params(), "C": self.C}


@dataclass(frozen=True)
class SgdSpec(ModelSpec):
    """TF-IDF + logistic loss trained by SGD, so the learning rate is an explicit hyperparameter."""

    eta0: float = 0.1
    alpha: float = 1e-4
    epochs: int = 50
    extra: dict[str, Any] = field(default_factory=dict)

    def classifier(self) -> SGDClassifier:
        return SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=self.eta0,
            alpha=self.alpha,
            max_iter=self.epochs,
            tol=None,
            class_weight="balanced",
            random_state=SEED,
            **self.extra,
        )

    def params(self) -> dict[str, object]:
        return {**super().params(), "eta0": self.eta0, "alpha": self.alpha, "epochs": self.epochs}


@dataclass(frozen=True)
class UnionLogRegSpec(LogRegSpec):
    """Word n-grams + character n-grams side by side, then logistic regression.

    Words carry meaning ("hire", "rebar"); character n-grams survive Arabic prefixes,
    plurals, OCR slips and unseen spellings ("bricks" still shares n-grams with "brick").
    """

    char_range: tuple[int, int] = (2, 5)

    def build(self) -> Pipeline:
        word = TfidfVectorizer(
            preprocessor=preprocess, analyzer="word", ngram_range=self.ngram_range, sublinear_tf=True
        )
        char = TfidfVectorizer(
            preprocessor=preprocess, analyzer="char_wb", ngram_range=self.char_range, sublinear_tf=True
        )
        return Pipeline(
            [("tfidf", FeatureUnion([("word", word), ("char", char)])), ("clf", self.classifier())]
        )

    def params(self) -> dict[str, object]:
        return {**super().params(), "analyzer": "word+char_wb", "char_range": str(self.char_range)}


CANDIDATES: tuple[ModelSpec, ...] = (
    LogRegSpec(name="word_tfidf_logreg", analyzer="word", ngram_range=(1, 2), C=10.0),
    LogRegSpec(name="char_tfidf_logreg", analyzer="char_wb", ngram_range=(2, 5), C=10.0),
    SgdSpec(name="char_tfidf_sgd", analyzer="char_wb", ngram_range=(2, 5), eta0=0.1),
    UnionLogRegSpec(name="word_char_tfidf_logreg", ngram_range=(1, 2), char_range=(2, 5), C=10.0),
)

# Chosen on the validation (challenge) set with synthetic augmentation; confirmed once on
# data/test_set_v2.csv. See docs/MODEL_REPORT.md and scripts/run_experiments.py.
PRODUCTION: ModelSpec = CANDIDATES[-1]
