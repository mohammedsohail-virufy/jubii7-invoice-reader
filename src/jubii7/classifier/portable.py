"""Portable model: TF-IDF (+ optional word/char union) + logistic regression as JSON weights.

Why: the GitHub Pages demo runs this package in the browser (Pyodide), where pickled
scikit-learn models are not portable across versions. Exporting the learned weights gives a
dependency-free model that returns the same probabilities (tests/test_portable.py checks
parity with scikit-learn to 1e-9, for word, char and word+char models).

PortableModel has `classes_` and `predict_proba`, so it plugs into Predictor and the cascade
unchanged (Liskov substitution).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from jubii7.text import preprocess

_TOKEN = re.compile(r"(?u)\b\w\w+\b")  # scikit-learn's default token_pattern
FORMAT = "jubii7-portable-tfidf-logreg/2"


def _export_vectorizer(tfidf: Any, offset: int) -> dict[str, object]:
    if tfidf.analyzer not in ("word", "char_wb") or not tfidf.sublinear_tf or tfidf.norm != "l2":
        raise ValueError("unsupported TF-IDF configuration")
    return {
        "analyzer": tfidf.analyzer,
        "ngram_range": list(tfidf.ngram_range),
        "offset": offset,
        "vocabulary": {term: int(i) for term, i in tfidf.vocabulary_.items()},
        "idf": [float(v) for v in tfidf.idf_],
    }


def export_model(pipeline: Any) -> dict[str, object]:
    """Pipeline(TfidfVectorizer | FeatureUnion of TfidfVectorizers, LogisticRegression) -> JSON weights."""
    features, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    if type(clf).__name__ != "LogisticRegression":
        raise ValueError("only logistic regression pipelines can be exported")
    parts = (
        [step for _, step in features.transformer_list]
        if hasattr(features, "transformer_list")
        else [features]
    )
    blocks, offset = [], 0
    for tfidf in parts:
        blocks.append(_export_vectorizer(tfidf, offset))
        offset += len(tfidf.vocabulary_)
    return {
        "format": FORMAT,
        "blocks": blocks,
        "classes": [str(c) for c in clf.classes_],
        "coef": [[float(v) for v in row] for row in clf.coef_],
        "intercept": [float(v) for v in clf.intercept_],
    }


class _Block:
    """One TfidfVectorizer(sublinear_tf=True, norm='l2'), re-implemented step for step."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.analyzer: str = spec["analyzer"]
        self.min_n, self.max_n = spec["ngram_range"]
        self.offset: int = spec.get("offset", 0)
        self.vocabulary: dict[str, int] = spec["vocabulary"]
        self.idf: list[float] = spec["idf"]

    def terms(self, doc: str) -> list[str]:
        return self._word_ngrams(doc) if self.analyzer == "word" else self._char_wb_ngrams(doc)

    def _word_ngrams(self, doc: str) -> list[str]:
        tokens = _TOKEN.findall(doc)
        return [
            " ".join(tokens[i : i + n])
            for n in range(self.min_n, self.max_n + 1)
            for i in range(len(tokens) - n + 1)
        ]

    def _char_wb_ngrams(self, doc: str) -> list[str]:
        """Same loop as scikit-learn: a word shorter than n is counted once, whole."""
        grams = []
        for word in doc.split():
            padded = f" {word} "
            for n in range(self.min_n, self.max_n + 1):
                offset = 0
                grams.append(padded[offset : offset + n])
                while offset + n < len(padded):
                    offset += 1
                    grams.append(padded[offset : offset + n])
                if offset == 0:
                    break
        return grams

    def vector(self, doc: str) -> dict[int, float]:
        counts = Counter(t for t in self.terms(doc) if t in self.vocabulary)
        weights = {}
        for term, count in counts.items():
            index = self.vocabulary[term]
            weights[index] = (1 + math.log(count)) * self.idf[index]  # sublinear tf x idf
        norm = math.sqrt(sum(v * v for v in weights.values()))
        return {self.offset + i: v / norm for i, v in weights.items()} if norm else {}


class PortableModel:
    def __init__(self, weights: dict[str, Any]) -> None:
        if "blocks" in weights:
            self.blocks = [_Block(b) for b in weights["blocks"]]
        else:  # format 1: a single vectorizer at the top level
            self.blocks = [_Block(weights)]
        self.classes_: list[str] = weights["classes"]
        self.coef: list[list[float]] = weights["coef"]
        self.intercept: list[float] = weights["intercept"]

    def _vector(self, text: str) -> dict[int, float]:
        doc = preprocess(text)
        x: dict[int, float] = {}
        for block in self.blocks:  # FeatureUnion: blocks sit side by side, each normalised on its own
            x.update(block.vector(doc))
        return x

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            x = self._vector(text)
            scores = [
                bias + sum(row[i] * v for i, v in x.items())
                for row, bias in zip(self.coef, self.intercept, strict=True)
            ]
            top = max(scores)
            exps = [math.exp(s - top) for s in scores]  # softmax (multinomial logistic regression)
            total = sum(exps)
            out.append([e / total for e in exps])
        return out
