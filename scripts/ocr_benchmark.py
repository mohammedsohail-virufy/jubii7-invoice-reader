"""End-to-end benchmark: scenario invoice images -> OCR -> scan analysis, against ground truth.

    cd scripts/ocr && npm install && cd ../..
    python scripts/ocr_benchmark.py

Uses the same clean-up as the website (greyscale, contrast stretch, upscale small photos) and the
same OCR engine (Tesseract.js 5, eng+ara). Writes reports/ocr_benchmark.json.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess  # nosec B404: fixed local node call
from pathlib import Path

from PIL import Image, ImageOps

from jubii7.api.app import default_classifier
from jubii7.scan import analyse
from jubii7.text import to_number

ROOT = Path(__file__).resolve().parents[1]
INVOICES = ROOT / "data" / "synthetic" / "invoices"
WORK = ROOT / "reports" / "ocr"
TOL = 0.01
PSM = "4"  # same as the website: single column + kept spacing


def browser_cleanup(src: Path, dst: Path) -> None:
    """Mirror drawToCanvas() in the web app: upscale small images, greyscale, contrast stretch."""
    img = Image.open(src).convert("L")
    scale = min(2.2, 2600 / max(img.size))
    if scale > 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    ImageOps.autocontrast(img).save(dst)


def run_ocr(images: list[Path]) -> dict[str, float]:
    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found: install Node.js, then `npm install` in scripts/ocr")
    out = subprocess.run(  # noqa: S603  # nosec B603
        [node, str(ROOT / "scripts/ocr/ocr.js"), str(WORK), *map(str, images)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PSM": PSM},
    )
    return {r["image"]: r["confidence"] for r in map(json.loads, out.stdout.splitlines())}


def truth_lines(inv: dict) -> list[dict]:  # type: ignore[type-arg]
    return [ln for g in inv["groups"] for ln in g["lines"]]


def score(doc: dict, scenario: str, text: str, classifier) -> dict[str, object]:  # type: ignore[no-untyped-def,type-arg]
    report = analyse(text, classifier).to_dict()
    lines = truth_lines(doc)
    found = report["lines"]
    matched, correct_category = 0, 0
    for ln in lines:  # a truth line is "read" if a scanned line carries its printed amount
        amount = to_number(ln["amount"])
        hit = next((f for f in found if any(abs(n - amount) <= TOL for n in f["numbers"])), None)
        if hit:
            matched += 1
            correct_category += hit["category"] == ln["_category"]
    checks = {i["check"] for i in report["issues"]}  # caught = flagged at any severity
    errors = [i for i in report["issues"] if i["severity"] == "ERROR"]
    planted = {
        "line_maths": "scan_line_maths",
        "invalid_date": "scan_dates",
        "vat_pre_discount": "scan_vat",
    }.get(scenario)
    return {
        "truth_lines": len(lines),
        "lines_read": matched,
        "category_correct": correct_category,
        "planted_check": planted,
        "planted_caught": None if planted is None else planted in checks,
        "false_error_on_clean": bool(errors) if scenario == "clean" else None,
        "review_flags_on_clean": len(report["issues"]) if scenario == "clean" else None,
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader((INVOICES / "manifest.csv").open(encoding="utf-8")))
    images = []
    for row in manifest:
        for variant, suffix in (("scan", "_scan.png"), ("photo", "_photo.jpg")):
            dst = WORK / f"{row['id']}_{variant}.png"
            browser_cleanup(INVOICES / f"{row['id']}{suffix}", dst)
            images.append(dst)
    confidence = run_ocr(images)
    classifier = default_classifier(ROOT)
    results = []
    for row in manifest:
        doc = json.loads((INVOICES / f"{row['id']}.json").read_text(encoding="utf-8"))
        for variant in ("scan", "photo"):
            name = f"{row['id']}_{variant}.png"
            text = (WORK / f"{name}.txt").read_text(encoding="utf-8")
            results.append(
                {
                    "id": row["id"],
                    "scenario": row["scenario"],
                    "variant": variant,
                    "ocr_confidence": round(confidence[name], 1),
                    **score(doc, row["scenario"], text, classifier),
                }
            )
    summary = {}
    for variant in ("scan", "photo"):
        rs = [r for r in results if r["variant"] == variant]
        truth = sum(r["truth_lines"] for r in rs)
        read = sum(r["lines_read"] for r in rs)
        planted = [r for r in rs if r["planted_caught"] is not None]
        summary[variant] = {
            "ocr_confidence_mean": round(sum(r["ocr_confidence"] for r in rs) / len(rs), 1),
            "line_items_read": f"{read}/{truth}",
            "line_items_read_pct": round(100 * read / truth, 1),
            "category_correct_of_read_pct": round(
                100 * sum(r["category_correct"] for r in rs) / max(read, 1), 1
            ),
            "planted_errors_caught": f"{sum(bool(r['planted_caught']) for r in planted)}/{len(planted)}",
            "false_errors_on_clean": sum(bool(r["false_error_on_clean"]) for r in rs),
            "review_flags_on_clean": sum(r["review_flags_on_clean"] or 0 for r in rs),
        }
    out = {"summary": summary, "documents": results}
    (ROOT / "reports" / "ocr_benchmark.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
