"""Reproduce the model-improvement experiment (docs/MODEL_REPORT.md, "Round 2").

    python scripts/run_experiments.py

1. Feature sets x {real only, real + synthetic}: CV on real rows (shown, but not trusted once
   synthetic data is added) and the challenge set (validation).
2. Selection grid on validation only: synthetic size x C.
3. Final test set v2 (written before selection, committed a8e1020), baseline vs production,
   with a paired bootstrap of the differences.
Writes reports/experiments/augmentation.json and figures/11_augmentation_experiment.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from jubii7.classifier.augment import cv_real_validation, synthetic_frame, training_frame
from jubii7.classifier.data import load_dataset
from jubii7.classifier.evaluate import evaluate_challenge
from jubii7.classifier.models import LogRegSpec, UnionLogRegSpec
from jubii7.classifier.rules import KeywordRules

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "experiments"


def bootstrap(base: pd.DataFrame, new: pd.DataFrame, reps: int = 5000) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(0)
    labels = sorted(base["label"].unique())
    diffs: dict[str, list[float]] = {"model_f1": [], "cascade_f1": [], "model_automation": []}
    for _ in range(reps):
        s = rng.integers(0, len(base), len(base))

        def f1(frame: pd.DataFrame, col: str, s: np.ndarray = s) -> float:
            return float(
                f1_score(
                    frame["label"].iloc[s],
                    frame[col].iloc[s],
                    average="macro",
                    labels=labels,
                    zero_division=0,
                )
            )

        diffs["model_f1"].append(f1(new, "model") - f1(base, "model"))
        diffs["cascade_f1"].append(f1(new, "cascade") - f1(base, "cascade"))
        auto = (new["model_confidence"].iloc[s] >= 0.5).mean() - (
            base["model_confidence"].iloc[s] >= 0.5
        ).mean()
        diffs["model_automation"].append(float(auto))
    return {
        k: {
            "mean": round(float(np.mean(v)), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])],
        }
        for k, v in diffs.items()
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    real = load_dataset(ROOT / "data/lines.csv").frame
    val = load_dataset(ROOT / "data/challenge_set.csv").frame
    test = load_dataset(ROOT / "data/test_set_v2.csv").frame
    evaluation_texts = pd.concat([real["text"], val["text"], test["text"]])
    rules = KeywordRules()

    matrix = []
    specs = [
        LogRegSpec(name="word", analyzer="word", ngram_range=(1, 2), C=10.0),
        LogRegSpec(name="char", analyzer="char_wb", ngram_range=(2, 5), C=10.0),
        UnionLogRegSpec(name="word+char", C=10.0),
    ]
    for spec in specs:
        for synthetic in (None, synthetic_frame(60, exclude=evaluation_texts)):
            cv = cv_real_validation(spec, real, synthetic)
            ch, _ = evaluate_challenge(spec, training_frame(real, synthetic), val, rules)
            matrix.append(
                {
                    "model": spec.name,
                    "synthetic_rows": 0 if synthetic is None else len(synthetic),
                    "cv_f1_real_rows": round(cv.f1_mean, 4),
                    "validation": ch,
                }
            )

    grid = []
    for n in (60, 150, 300):
        synthetic = synthetic_frame(n, exclude=evaluation_texts)
        for c in (3.0, 10.0, 30.0):
            ch, _ = evaluate_challenge(
                UnionLogRegSpec(name="u", C=c), training_frame(real, synthetic), val, rules
            )
            grid.append({"per_category": n, "synthetic_rows": len(synthetic), "C": c, "validation": ch})

    baseline = LogRegSpec(name="baseline_word_real_only", analyzer="word", ngram_range=(1, 2), C=10.0)
    production = UnionLogRegSpec(name="word_char_synthetic", C=10.0)
    synthetic = synthetic_frame(150, exclude=evaluation_texts)
    base_sum, base_rows = evaluate_challenge(baseline, real, test, rules)
    new_sum, new_rows = evaluate_challenge(production, training_frame(real, synthetic), test, rules)
    result = {
        "matrix": matrix,
        "selection_grid": grid,
        "final_test_v2": {
            "baseline": base_sum,
            "production": new_sum,
            "bootstrap_diff": bootstrap(base_rows, new_rows),
        },
    }
    (OUT / "augmentation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    metrics = [
        ("model_f1", "model macro-F1"),
        ("cascade_f1", "rules → model F1"),
        ("model_automation", "model decides itself"),
        ("cascade_automation", "decided automatically"),
    ]
    x = np.arange(len(metrics))
    for off, (name, summary, colour) in zip(
        (-0.2, 0.2), (("current", base_sum, "#97A3BC"), ("improved", new_sum, "#3D7BFF")), strict=True
    ):
        vals = [summary[m] for m, _ in metrics]
        ax.bar(x + off, vals, 0.4, label=name, color=colour)
        for xi, v in zip(x + off, vals, strict=True):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_title("Final test set v2 (30 new lines, scored once): current vs improved model", fontsize=11)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/11_augmentation_experiment.png", dpi=150)
    print(json.dumps(result["final_test_v2"], indent=2))


if __name__ == "__main__":
    main()
