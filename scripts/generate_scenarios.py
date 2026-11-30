"""Render scenario invoices to PNG: a clean scan and a phone-photo version of each.

    python scripts/generate_scenarios.py [--per-scenario 1] [--browser PATH]

Writes data/synthetic/invoices/<id>.json (ground truth, incl. the planted scenario),
<id>_scan.png and <id>_photo.jpg, plus manifest.csv. All documents are fictitious.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
import subprocess  # nosec B404: fixed local browser call
import tempfile
from pathlib import Path

from PIL import Image, ImageFilter

from jubii7.synth.invoices import generate_scenarios

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic" / "invoices"
BROWSERS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "chromium",
    "google-chrome",
)
CSS = """body{font:19px Arial,sans-serif;margin:36px;color:#111;background:#fff}h1{font-size:26px;margin:0}
table{border-collapse:collapse;width:100%;margin:14px 0}td,th{border:1px solid #333;padding:7px;text-align:left}
.box{display:flex;justify-content:space-between}.r{text-align:right}.note{color:#666;font-size:13px}"""


def page(inv: dict) -> str:  # type: ignore[type-arg]
    e = html.escape
    rows = "".join(
        f"<tr><td>{ln['no']}</td><td>{e(ln['desc_en'])}<br><span dir='rtl'>{e(ln['desc_ar'])}</span></td>"
        f"<td>{e(ln['unit'])}</td><td>{e(str(ln['ordered']))}</td><td>{e(str(ln['delivered']))}</td>"
        f"<td>{e(ln['unit_price'])}</td><td>{e(ln['amount'])}</td></tr>"
        for g in inv["groups"]
        for ln in g["lines"]
    )
    t, s = inv["totals"], inv["supplier"]
    paid = ", ".join(k for k, v in inv["payment"].items() if v)
    discount = f"{e(t['discount_label'])} {e(t['discount'])}<br>" if t["discount_label"] else ""
    return f"""<!doctype html><meta charset="utf-8"><style>{CSS}</style>
<div class="box"><div><h1>{e(s["name_en"])}</h1>{e(s["address"])}<br>TRN {e(s["trn"])}</div>
<div dir="rtl"><h1>{e(s["name_ar"])}</h1>فاتورة ضريبية</div></div>
<p>Tax Invoice No. {e(inv["invoice_no"])} &nbsp; Date {e(inv["date"])} &nbsp; Customer TRN {e(inv["customer_trn"])}</p>
<table><tr><th>#</th><th>Description</th><th>Unit</th><th>Ordered</th><th>Delivered</th><th>Unit price</th>
<th>Amount AED</th></tr>{rows}</table>
<p>Subtotal Site A {e(inv["groups"][0]["subtotal"])}<br>Subtotal Site B {e(inv["groups"][1]["subtotal"])}<br>
Total before discount {e(t["total_before_discount"])}<br>{discount}Taxable amount {e(t["taxable_amount"])}<br>
VAT 5% {e(t["vat"])}<br><b>Grand total {e(t["grand_total"])}</b><br>Amount in words (value) {e(inv["amount_in_words_value"])}</p>
<p>Payment: {e(paid)} &nbsp; D1 delivery {e(inv["deliveries"][0]["planned_date"])}</p>
<p>{e(inv["terms_en"])} <span dir="rtl">{e(inv["terms_ar"])}</span></p>
<p class="note">SAMPLE DOCUMENT · all names, numbers and companies are fictitious · scenario test set</p>"""


def phone_photo(scan: Path, out: Path, seed: int) -> None:
    """Degrade a clean render like a WhatsApp photo: small, tilted, soft, noisy, compressed."""
    rng = random.Random(seed)
    img = Image.open(scan).convert("L")
    img = img.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=235)
    img = img.resize((720, int(img.height * 720 / img.width)), Image.LANCZOS)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    noise = Image.effect_noise(img.size, rng.uniform(6, 14))
    img = Image.blend(img, noise, 0.08)
    img.convert("RGB").save(out, "JPEG", quality=55)


def render(browser: str, html_text: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "invoice.html"
        src.write_text(html_text, encoding="utf-8")
        subprocess.run(  # noqa: S603  # nosec B603
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=1240,1400",
                f"--screenshot={out}",
                src.as_uri(),
            ],
            check=True,
            capture_output=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-scenario", type=int, default=1)
    parser.add_argument("--browser", default=None)
    args = parser.parse_args()
    browser = next(
        (b for b in ([args.browser] if args.browser else BROWSERS) if Path(b).exists() or shutil.which(b)),
        None,
    )
    if not browser:
        raise SystemExit("no Chrome/Edge found: pass --browser PATH")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, sc in enumerate(generate_scenarios(per_scenario=args.per_scenario)):
        doc_id = sc.invoice["invoice_no"]
        truth = {k: v for k, v in sc.invoice.items()}
        (OUT / f"{doc_id}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
        scan = OUT / f"{doc_id}_scan.png"
        render(browser, page(sc.invoice), scan)
        phone_photo(scan, OUT / f"{doc_id}_photo.jpg", seed=i)
        lines = [ln for g in sc.invoice["groups"] for ln in g["lines"]]
        rows.append(
            {"id": doc_id, "scenario": sc.name, "expected_check": sc.expected_check, "line_items": len(lines)}
        )
        print(f"{doc_id}  {sc.name}")
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
