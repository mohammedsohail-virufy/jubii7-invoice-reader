"""Product catalogue for synthetic invoices: what each category sells, in English and Arabic.

Written from data/labelling_guide.md and general UAE building-materials trade terms. It must
not use any word that is unique to data/challenge_set.csv (enforced by a test).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    category: str
    en: str
    ar: str
    sizes: tuple[str, ...]
    units: tuple[str, ...]  # (English unit, Arabic unit) pairs flattened as "en|ar"
    price: tuple[float, float]  # unit price range, AED


CATALOGUE: tuple[Item, ...] = (
    # cement: binders sold by the bag or tonne
    Item(
        "cement",
        "Portland cement",
        "أسمنت بورتلاند",
        ("50 kg", "40 kg", "bag"),
        ("bag|كيس", "tonne|طن"),
        (16, 22),
    ),
    Item("cement", "OPC cement", "أسمنت عادي", ("42.5", "52.5", "50 kg"), ("bag|كيس", "tonne|طن"), (15, 21)),
    Item(
        "cement", "Sulphate resistant cement SRC", "أسمنت مقاوم للكبريتات", ("50 kg",), ("bag|كيس",), (19, 26)
    ),
    Item("cement", "White cement", "أسمنت أبيض", ("25 kg", "40 kg"), ("bag|كيس",), (28, 40)),
    Item("cement", "Masonry cement", "أسمنت بناء", ("40 kg",), ("bag|كيس",), (17, 23)),
    Item("cement", "Rapid hardening cement", "أسمنت سريع التصلب", ("50 kg",), ("bag|كيس",), (22, 30)),
    Item(
        "cement", "Cement based tile adhesive", "لاصق بلاط أسمنتي", ("20 kg", "25 kg"), ("bag|كيس",), (24, 38)
    ),
    Item("cement", "Ready mix mortar", "مونة أسمنتية جاهزة", ("40 kg",), ("bag|كيس",), (18, 27)),
    Item("cement", "Cement bulk", "أسمنت سائب", ("per tonne",), ("tonne|طن",), (280, 360)),
    # steel: metal used for structure
    Item(
        "steel",
        "Rebar",
        "حديد تسليح",
        ("8 mm", "10 mm", "12 mm", "16 mm", "20 mm", "25 mm"),
        ("tonne|طن",),
        (2500, 3100),
    ),
    Item(
        "steel",
        "Reinforcement steel grade 60",
        "حديد تسليح درجة ٦٠",
        ("12 mm", "16 mm"),
        ("tonne|طن",),
        (2550, 3050),
    ),
    Item("steel", "Welded steel mesh", "شبك حديد ملحوم", ("A142", "A193", "A252"), ("sheet|لوح",), (85, 160)),
    Item("steel", "Binding wire", "سلك ربط", ("1.2 mm", "1.6 mm"), ("coil|لفة",), (60, 95)),
    Item("steel", "Steel I-beam", "كمرة حديد", ("150 mm", "200 mm", "300 mm"), ("length|طول",), (320, 900)),
    Item("steel", "Steel channel", "مجرى حديد", ("100 mm", "150 mm"), ("length|طول",), (180, 420)),
    Item("steel", "Steel plate", "صاج حديد", ("6 mm", "10 mm"), ("sheet|لوح",), (450, 1100)),
    Item(
        "steel", "Anchor bolt", "مسمار تثبيت حديد", ("M12", "M16", "M20"), ("piece|قطعة", "box|علبة"), (3, 9)
    ),
    Item("steel", "Steel hollow section", "مقطع حديد مجوف", ("50x50", "100x50"), ("length|طول",), (90, 260)),
    # aggregates: loose granular fill by m3 or tonne
    Item("aggregates", "Washed sand", "رمل مغسول", ("",), ("m³|م³", "tonne|طن"), (55, 80)),
    Item("aggregates", "Dune sand", "رمل صحراوي", ("",), ("m³|م³",), (30, 50)),
    Item("aggregates", "Black sand", "رمل أسود", ("",), ("m³|م³",), (60, 85)),
    Item("aggregates", "Gravel", "حصى", ("10 mm", "20 mm", "40 mm"), ("m³|م³", "tonne|طن"), (45, 75)),
    Item("aggregates", "Washed gravel", "حصى مغسول", ("10 mm", "20 mm"), ("tonne|طن",), (50, 80)),
    Item("aggregates", "Crushed gabbro", "كسارة جابرو", ("5 mm", "10 mm", "20 mm"), ("tonne|طن",), (55, 85)),
    Item("aggregates", "Crushed stone", "كسارة", ("10 mm", "20 mm"), ("tonne|طن",), (40, 70)),
    Item("aggregates", "Road base material", "مادة أساس طرق", ("",), ("tonne|طن", "m³|م³"), (35, 60)),
    Item("aggregates", "Fill sand", "رمل ردم", ("",), ("m³|م³",), (25, 45)),
    # blocks: pre-formed masonry units counted by the piece
    Item(
        "blocks",
        "Hollow block",
        "بلوك مجوف",
        ("10 cm", "15 cm", "20 cm"),
        ("piece|حبة", "pallet|طبلية"),
        (2.2, 4.5),
    ),
    Item("blocks", "Solid block", "بلوك مصمت", ("10 cm", "15 cm", "20 cm"), ("piece|حبة",), (2.5, 5)),
    Item("blocks", "Insulated block", "بلوك عازل", ("20 cm", "25 cm"), ("piece|حبة",), (5, 9)),
    Item("blocks", "Thermal block", "بلوك حراري", ("20 cm",), ("piece|حبة",), (5.5, 9.5)),
    Item("blocks", "Concrete block", "بلوك خرساني", ("15 cm", "20 cm"), ("piece|حبة",), (2.6, 4.8)),
    Item("blocks", "Interlock paver", "انترلوك", ("6 cm", "8 cm"), ("m²|م²",), (28, 55)),
    Item("blocks", "Kerbstone", "بردورة", ("50 cm", "100 cm"), ("piece|حبة",), (9, 22)),
    Item("blocks", "Cement brick", "طابوق أسمنتي", ("standard",), ("piece|حبة",), (0.6, 1.2)),
    # services: anything that is not a material
    Item("services", "Delivery charge", "رسوم التوصيل", ("",), ("trip|رحلة",), (150, 600)),
    Item("services", "Transport to site", "نقل إلى الموقع", ("",), ("trip|رحلة",), (200, 700)),
    Item(
        "services",
        "Crane hire",
        "إيجار رافعة",
        ("per hour", "per day"),
        ("hour|ساعة", "day|يوم"),
        (180, 1500),
    ),
    Item("services", "Concrete pump hire", "إيجار مضخة خرسانة", ("per day",), ("day|يوم",), (900, 2200)),
    Item(
        "services",
        "Labour charges",
        "أجور عمال",
        ("unloading", "loading"),
        ("hour|ساعة", "day|يوم"),
        (25, 250),
    ),
    Item("services", "Cube test lab charges", "رسوم فحص مكعبات", ("",), ("test|فحص",), (60, 180)),
    Item("services", "Waste removal", "ترحيل نفايات", ("",), ("trip|رحلة",), (250, 650)),
    Item("services", "Loading and unloading", "تحميل وتنزيل", ("",), ("trip|رحلة",), (80, 300)),
)

# The guide's tie-break: "delivery of X" is a service, whatever X is.
SERVICE_OF = (("Delivery of", "توصيل"), ("Transport of", "نقل"), ("Unloading of", "تنزيل"))
MATERIAL_NOUNS = {
    "cement": ("cement bags", "أكياس أسمنت"),
    "steel": ("rebar", "حديد تسليح"),
    "aggregates": ("sand", "رمل"),
    "blocks": ("blocks", "بلوك"),
}
