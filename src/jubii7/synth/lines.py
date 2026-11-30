"""Generate labelled invoice lines (English and Arabic) with realistic variation.

Variation mirrors what real invoices and OCR produce: Arabic-Indic digits, sizes and units in
different places, casing, abbreviations, missing spaces and small typos.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from jubii7.synth.catalogue import CATALOGUE, MATERIAL_NOUNS, SERVICE_OF, Item

_ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@dataclass(frozen=True)
class SynthLine:
    text: str
    label: str
    language: str  # "en" or "ar"
    template: str


def _typo(text: str, rng: random.Random) -> str:
    """One small OCR-style slip: drop, double or swap a letter (not in very short words)."""
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w, j = words[i], rng.randrange(1, len(words[i]) - 1)
    words[i] = rng.choice(
        [w[:j] + w[j + 1 :], w[:j] + w[j] + w[j:], w[: j - 1] + w[j] + w[j - 1] + w[j + 1 :]]
    )
    return " ".join(words)


def _english(item: Item, rng: random.Random) -> str:
    size = rng.choice(item.sizes)
    unit = rng.choice(item.units).split("|")[0]
    parts = [item.en] + ([size] if size else [])
    if rng.random() < 0.3:
        parts.append(f"per {unit}")
    text = " ".join(parts)
    style = rng.random()
    if style < 0.15:
        text = text.upper()
    elif style < 0.3:
        text = text.lower()
    return text


def _arabic(item: Item, rng: random.Random) -> str:
    size = rng.choice(item.sizes)
    size_ar = size.replace("mm", "مم").replace("cm", "سم").replace("kg", "كجم")
    text = " ".join(p for p in (item.ar, size_ar if rng.random() < 0.7 else "") if p)
    if rng.random() < 0.6:  # Arabic invoices usually print Arabic-Indic digits
        text = text.translate(_ARABIC_DIGITS)
    return text


def generate_lines(per_category: int = 60, seed: int = 7) -> list[SynthLine]:
    """Balanced synthetic lines: per_category for each of the 5 classes, half English half Arabic."""
    # Seeded random for reproducible synthetic data, not for security.
    rng = random.Random(seed)  # nosec B311
    by_category: dict[str, list[Item]] = {}
    for item in CATALOGUE:
        by_category.setdefault(item.category, []).append(item)

    lines: dict[str, SynthLine] = {}
    for category, items in by_category.items():
        attempts = 0
        made = 0
        while made < per_category and attempts < per_category * 40:
            attempts += 1
            language = "ar" if made % 2 else "en"
            if category == "services" and rng.random() < 0.35:  # tie-break examples
                line = _service_of(rng, language)
            else:
                item = rng.choice(items)
                text = _english(item, rng) if language == "en" else _arabic(item, rng)
                if rng.random() < 0.1:
                    text = _typo(text, rng)
                line = SynthLine(text, category, language, item.en)
            if line.text not in lines:
                lines[line.text] = line
                made += 1
    return list(lines.values())


def _service_of(rng: random.Random, language: str) -> SynthLine:
    verb_en, verb_ar = rng.choice(SERVICE_OF)
    noun_en, noun_ar = MATERIAL_NOUNS[rng.choice(list(MATERIAL_NOUNS))]
    if language == "en":
        text = f"{verb_en} {noun_en}" + (" to site" if rng.random() < 0.5 else "")
    else:
        text = f"{verb_ar} {noun_ar}" + (" للموقع" if rng.random() < 0.5 else "")
    return SynthLine(text, "services", language, "service_of_material")
