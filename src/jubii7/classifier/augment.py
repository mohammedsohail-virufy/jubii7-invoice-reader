"""Training with synthetic augmentation, validated on real rows only.

Synthetic lines only ever enter the *training* side of a split. Every score is computed on
real data (CV folds of the labelled lines, or the unseen challenge set), so augmentation can't
flatter the metric with lines that look like its own training data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from jubii7.classifier import SEED
from jubii7.classifier.models import ModelSpec
from jubii7.synth.lines import generate_lines
from jubii7.text import preprocess

N_SPLITS, N_REPEATS = 5, 5
SYNTH_PER_CATEGORY = 150


def synthetic_frame(per_category: int = 60, seed: int = 7, exclude: pd.Series | None = None) -> pd.DataFrame:
    """Synthetic lines, minus any whose normalised text equals a real line (no copies of evaluation rows)."""
    frame = pd.DataFrame(
        [
            {"text": s.text, "label": s.label, "source": "synthetic"}
            for s in generate_lines(per_category, seed)
        ]
    )
    if exclude is not None:
        taken = {preprocess(t) for t in exclude}
        frame = frame[~frame["text"].map(preprocess).isin(taken)].reset_index(drop=True)
    return frame


@dataclass
class AugmentedCv:
    f1_mean: float
    f1_std: float
    fold_scores: list[float]


def cv_real_validation(spec: ModelSpec, real: pd.DataFrame, synthetic: pd.DataFrame | None) -> AugmentedCv:
    """Repeated stratified k-fold over the real rows; synthetic rows are added to every training fold."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    scores = []
    for train_idx, valid_idx in cv.split(real["text"], real["label"]):
        train = real.iloc[train_idx]
        if synthetic is not None:
            train = pd.concat([train, synthetic], ignore_index=True)
        model = spec.build().fit(train["text"], train["label"])
        valid = real.iloc[valid_idx]
        scores.append(float(f1_score(valid["label"], model.predict(valid["text"]), average="macro")))
    return AugmentedCv(float(np.mean(scores)), float(np.std(scores)), scores)


def training_frame(real: pd.DataFrame, synthetic: pd.DataFrame | None) -> pd.DataFrame:
    return real if synthetic is None else pd.concat([real, synthetic], ignore_index=True)
