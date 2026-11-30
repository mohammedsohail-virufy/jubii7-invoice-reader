from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from jubii7.classifier import LABELS
from jubii7.invoice import Severity, default_checker
from jubii7.invoice.loader import parse_invoice
from jubii7.synth.invoices import SCENARIOS, generate_scenarios
from jubii7.synth.lines import generate_lines
from jubii7.text import preprocess

ROOT = Path(__file__).resolve().parents[1]
_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def _words(texts: object) -> set[str]:
    return {t for s in texts for t in _TOKEN.findall(preprocess(str(s))) if not any(c.isdigit() for c in t)}


def test_leakage_guard_generator_never_uses_challenge_only_words() -> None:
    """The unseen challenge set stays unseen: no word unique to it may appear in synthetic training text."""
    train = _words(pd.read_csv(ROOT / "data/lines.csv")["text"])
    guide = _words([(ROOT / "data/labelling_guide.md").read_text(encoding="utf-8")])
    challenge_only = _words(pd.read_csv(ROOT / "data/challenge_set.csv")["text"]) - train - guide
    synthetic = _words(line.text for line in generate_lines(per_category=200))
    assert synthetic & challenge_only == set()


def test_no_synthetic_line_copies_a_challenge_line() -> None:
    challenge = {preprocess(t) for t in pd.read_csv(ROOT / "data/challenge_set.csv")["text"]}
    assert not challenge & {preprocess(line.text) for line in generate_lines(per_category=200)}


def test_lines_are_balanced_bilingual_and_deterministic() -> None:
    lines = generate_lines(per_category=40, seed=3)
    counts = pd.Series([line.label for line in lines]).value_counts()
    assert set(counts.index) == set(LABELS) and counts.min() == 40
    assert {line.language for line in lines} == {"en", "ar"}
    assert [x.text for x in lines] == [x.text for x in generate_lines(per_category=40, seed=3)]


def test_service_tie_break_lines_are_services() -> None:
    tie = [line for line in generate_lines(per_category=100) if line.template == "service_of_material"]
    assert tie and all(line.label == "services" for line in tie)


@pytest.mark.parametrize(
    "scenario", generate_scenarios(per_scenario=3), ids=lambda s: f"{s.name}-{s.invoice['invoice_no']}"
)
def test_checker_catches_every_planted_error(scenario) -> None:  # type: ignore[no-untyped-def]
    """Recall on planted errors, and no false alarms on clean invoices."""
    report = default_checker().run(parse_invoice(scenario.invoice))
    fired = {issue.check for issue in report.issues if issue.severity is not Severity.INFO}
    if scenario.name == "clean":
        assert fired == set()
    else:
        assert scenario.expected_check in fired


def test_every_scenario_is_covered() -> None:
    assert {s.name for s in generate_scenarios(per_scenario=1)} == set(SCENARIOS)
