"""Scenario invoices: valid invoices from the catalogue, then one known error planted in each.

Each scenario says which rule must fire, so the checker and the scan pipeline can be
measured (recall on planted errors, false alarms on clean invoices).
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

from jubii7.synth.catalogue import CATALOGUE

_AR = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

# scenario -> the checker rule that must report it
SCENARIOS: dict[str, str] = {
    "clean": "",
    "line_maths": "line_amount",
    "subtotal": "subtotal",
    "vat_pre_discount": "vat_base",
    "words_mismatch": "amount_in_words",
    "two_payment_methods": "payment_method",
    "terms_conflict": "bilingual_terms",
    "invalid_date": "delivery_date",
    "short_delivery": "short_delivery",
    "missing_signature": "signatures",
    "bad_trn": "trn_format",
}


@dataclass
class Scenario:
    name: str
    expected_check: str
    invoice: dict[str, Any] = field(repr=False)


def _money(value: float) -> str:
    return f"{value:,.2f}"


# Realistic quantity ranges per unit (first unit of each item matches its price range).
QTY_BY_UNIT = {
    "bag": (20, 500),
    "tonne": (1, 30),
    "sheet": (10, 120),
    "coil": (5, 60),
    "length": (2, 40),
    "piece": (100, 2500),
    "box": (1, 20),
    "m³": (5, 60),
    "m²": (20, 300),
    "pallet": (1, 20),
    "trip": (1, 4),
    "hour": (2, 12),
    "day": (1, 5),
    "test": (3, 12),
}


def _line(rng: random.Random, no: int, category_items: list[Any]) -> dict[str, Any]:
    item = rng.choice(category_items)
    unit_en, unit_ar = item.units[0].split("|")  # price ranges are quoted per the item's first unit
    qty = rng.randint(*QTY_BY_UNIT[unit_en])
    price = round(rng.uniform(*item.price), 2)
    size = rng.choice(item.sizes)
    qty_text = str(qty).translate(_AR) if rng.random() < 0.25 else f"{qty:,}"
    return {
        "no": no,
        "desc_en": f"{item.en} {size}".strip(),
        "desc_ar": item.ar,
        "unit": unit_ar if rng.random() < 0.6 else unit_en,
        "ordered": qty_text,
        "delivered": qty_text,
        "unit_price": _money(price),
        "amount": _money(round(qty * price, 2)),
        "_category": item.category,
    }


def valid_invoice(seed: int) -> dict[str, Any]:
    """A fully consistent invoice: every rule passes."""
    # Seeded random for reproducible synthetic data, not for security.
    rng = random.Random(seed)  # nosec B311
    materials = [i for i in CATALOGUE if i.category != "services"]
    services = [i for i in CATALOGUE if i.category == "services"]
    lines_a = [_line(rng, n, materials) for n in range(1, rng.randint(3, 5))]
    lines_b = [_line(rng, n, materials) for n in range(len(lines_a) + 1, len(lines_a) + rng.randint(2, 4))]
    lines_b.append(_line(rng, len(lines_a) + len(lines_b) + 1, services))
    groups: list[dict[str, Any]] = [
        {"name": "Site A - Foundation", "lines": lines_a},
        {"name": "Site B - Walls & roof", "lines": lines_b},
    ]
    for g in groups:
        g["subtotal"] = _money(sum(float(ln["amount"].replace(",", "")) for ln in g["lines"]))
    sub_a, sub_b = (float(g["subtotal"].replace(",", "")) for g in groups)
    total = round(sub_a + sub_b, 2)
    rate = rng.choice([0.0, 0.02, 0.05])
    discount = round(sub_b * rate, 2)
    taxable = round(total - discount, 2)
    vat = round(taxable * 0.05, 2)
    grand = round(taxable + vat, 2)
    days = rng.choice([30, 45, 60])
    day = rng.randint(1, 20)
    return {
        "supplier": {
            "name_en": "SAMPLE BUILDING MATERIALS LLC",
            "name_ar": "مؤسسة نموذجية لمواد البناء",
            "address": "Industrial Area, UAE (fictitious)",
            "trn": "1" + "".join(rng.choice("0123456789") for _ in range(14)),
        },
        "invoice_no": f"SYN-{seed:04d}",
        "date": f"{day:02d}/11/2026",
        "customer_ar": "مؤسسة تجريبية للمقاولات",
        "customer_trn": "1" + "".join(rng.choice("0123456789") for _ in range(14)),
        "po_no": f"PO/{seed:04d}".translate(_AR),
        "delivery_to_ar": "موقع مشروع - أبوظبي",
        "payment": {"cash": False, "bank_transfer": True, "cheque": False, "credit": False},
        "groups": groups,
        "totals": {
            "total_before_discount": _money(total),
            "discount_label": f"Discount {rate * 100:g}% on Site B" if rate else "",
            "discount": f"({_money(discount)})",
            "taxable_amount": _money(taxable),
            "vat_rate": 0.05,
            "vat": _money(vat),
            "grand_total": _money(grand),
        },
        "amount_in_words_value": _money(grand),
        "deliveries": [
            {
                "id": "D1",
                "items": [1],
                "planned_date": f"{day + 1:02d}/11/2026",
                "received_by": "Site engineer",
            }
        ],
        "terms_en": f"Payment due within {days} days of invoice date.",
        "terms_ar": f"يستحق الدفع خلال {str(days).translate(_AR)} يوماً.",
        "terms_days_en": str(days),
        "terms_days_ar": str(days).translate(_AR),
        "customer_signature": "signed",
    }


def _plant(name: str, inv: dict[str, Any], rng: random.Random) -> None:  # noqa: C901 - one branch per scenario
    lines = [ln for g in inv["groups"] for ln in g["lines"]]
    t = inv["totals"]
    if name == "line_maths":  # digits swapped in an amount, totals left as printed
        ln = rng.choice(lines)
        value = float(ln["amount"].replace(",", ""))
        ln["amount"] = _money(round(value + rng.choice([90, -90, 900, 9, 45]), 2))
    elif name == "subtotal":
        g = rng.choice(inv["groups"])
        g["subtotal"] = _money(float(g["subtotal"].replace(",", "")) + 100)
    elif name == "vat_pre_discount":
        sub_b = float(inv["groups"][1]["subtotal"].replace(",", ""))
        if not t["discount_label"]:
            t["discount_label"] = "Discount 2% on Site B"
            discount = round(sub_b * 0.02, 2)
            t["discount"] = f"({_money(discount)})"
            total = float(t["total_before_discount"].replace(",", ""))
            t["taxable_amount"] = _money(round(total - discount, 2))
        total = float(t["total_before_discount"].replace(",", ""))
        vat = round(total * 0.05, 2)  # the classic mistake: VAT before the discount
        t["vat"] = _money(vat)
        t["grand_total"] = _money(round(float(t["taxable_amount"].replace(",", "")) + vat, 2))
        inv["amount_in_words_value"] = t["grand_total"]
    elif name == "words_mismatch":
        grand = float(t["grand_total"].replace(",", ""))
        inv["amount_in_words_value"] = _money(grand + 54)
    elif name == "two_payment_methods":
        inv["payment"]["cash"] = True
    elif name == "terms_conflict":
        inv["terms_days_ar"] = "٣٠" if inv["terms_days_en"] != "30" else "٤٥"
    elif name == "invalid_date":
        inv["deliveries"][0]["planned_date"] = rng.choice(["31/11/2026", "30/02/2027", "31/04/2027"])
    elif name == "short_delivery":
        ln = rng.choice(lines)
        delivered = float(
            str(ln["delivered"]).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")).replace(",", "")
        )
        ln["ordered"] = f"{int(delivered) + 2:,}"
    elif name == "missing_signature":
        inv["customer_signature"] = None
    elif name == "bad_trn":
        inv["customer_trn"] = inv["customer_trn"][:-2]


def generate_scenarios(per_scenario: int = 3, seed: int = 100) -> list[Scenario]:
    scenarios = []
    for s_index, (name, check) in enumerate(SCENARIOS.items()):
        for k in range(per_scenario):
            inv_seed = seed + s_index * 100 + k
            inv = valid_invoice(inv_seed)
            # Seeded random for reproducible synthetic data, not for security.
            _plant(name, inv, random.Random(inv_seed))  # nosec B311
            inv["_scenario"] = name
            scenarios.append(Scenario(name, check, copy.deepcopy(inv)))
    return scenarios
