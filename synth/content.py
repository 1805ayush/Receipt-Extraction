from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from decimal import Decimal, ROUND_HALF_UP


@dataclass
class Locale:
    code: str
    currency: str
    decimals: int          # 2 for USD, 0 for IDR
    tax_rate: Decimal
    service_rate: Decimal  # restaurant service charge, 0 if none
    store_pool: list
    item_pool: list        # (name, low_price, high_price)
    address_pool: list


def _q(value: Decimal, decimals: int) -> Decimal:
    quant = Decimal(1) if decimals == 0 else Decimal(10) ** -decimals
    return value.quantize(quant, rounding=ROUND_HALF_UP)


US = Locale(
    code="US",
    currency="USD",
    decimals=2,
    tax_rate=Decimal("0.0825"),
    service_rate=Decimal("0"),
    store_pool=[
        "BLUE OAK GROCERY", "Corner Market", "SUNRISE CAFE", "The Daily Grind",
        "PORT CITY HARDWARE", "Greenleaf Pharmacy", "RIVERSIDE DELI",
        "QuickStop #4417", "MAPLE & MAIN BOOKS", "Harbor Fuel & Go",
    ],
    item_pool=[
        ("Whole Milk 1gal", "3.49", "4.99"), ("Bananas /lb", "0.49", "0.79"),
        ("Sourdough Loaf", "3.99", "6.50"), ("Cold Brew 16oz", "3.75", "5.25"),
        ("AA Batteries 4pk", "4.99", "8.99"), ("Paper Towels", "5.49", "9.99"),
        ("Cheddar 8oz", "2.99", "5.49"), ("Ground Coffee 12oz", "7.99", "12.99"),
        ("Turkey Sandwich", "6.50", "9.75"), ("Sparkling Water 6pk", "3.99", "6.99"),
        ("Dish Soap", "2.49", "4.29"), ("Trail Mix", "4.25", "7.50"),
    ],
    address_pool=[
        "1420 Magnolia Ave", "88 Harbor St", "3305 Twin Oaks Rd",
        "12 Market Square", "701 Lakeview Blvd",
    ],
)

ID = Locale(
    code="ID",
    currency="IDR",
    decimals=0,
    tax_rate=Decimal("0.10"),
    service_rate=Decimal("0.05"),
    store_pool=[
        "WARUNG BALI SARI", "Kopi Kenangan", "AYAM GEPREK JOSS",
        "Toko Sembako Makmur", "BAKMI GADJAH MADA", "Nasi Padang Sederhana",
        "MIE ACEH TITI", "Sate Khas Senayan",
    ],
    item_pool=[
        ("Nasi Campur", "35000", "75000"), ("Es Teh Manis", "8000", "18000"),
        ("Ayam Bakar", "28000", "55000"), ("Kopi Susu", "18000", "32000"),
        ("Gado-Gado", "22000", "40000"), ("Sate Ayam 10", "30000", "60000"),
        ("Mie Goreng", "20000", "38000"), ("Jus Alpukat", "15000", "28000"),
        ("Nasi Putih", "5000", "10000"), ("Kerupuk", "3000", "8000"),
    ],
    address_pool=[
        "Jl. Legian No.112", "Jl. Sudirman Kav.5", "Jl. Malioboro No.7",
        "Jl. Gajah Mada No.20", "Jl. Raya Ubud No.44",
    ],
)

LOCALES = {"US": US, "ID": ID}


@dataclass
class GeneratedReceipt:
    """A fully-specified receipt: the ground truth as a plain dict, ready to be
    fed into `schema.Receipt(**data)` and rendered to an image."""
    data: dict
    locale_code: str


def generate_receipt_data(rng: random.Random, locale: Locale) -> GeneratedReceipt:
    dec = locale.decimals

    store = rng.choice(locale.store_pool)
    address = rng.choice(locale.address_pool)
    phone = _fake_phone(rng, locale)

    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 640))
    t = time(hour=rng.randint(7, 22), minute=rng.randint(0, 59))

    n_items = rng.randint(1, 8)
    items = []
    subtotal = Decimal("0")
    for _ in range(n_items):
        name, lo, hi = rng.choice(locale.item_pool)
        qty = Decimal(rng.choice([1, 1, 1, 2, 2, 3]))
        unit = _q(_rand_decimal(rng, Decimal(lo), Decimal(hi)), dec)
        total = _q(qty * unit, dec)
        subtotal += total
        items.append(
            {
                "name": name,
                "quantity": qty,
                "unit_price": unit,
                "total_price": total,
            }
        )

    subtotal = _q(subtotal, dec)
    tax = _q(subtotal * locale.tax_rate, dec)
    service = _q(subtotal * locale.service_rate, dec) if locale.service_rate else None

    discount = None
    if rng.random() < 0.15:  # occasional discount
        discount = _q(subtotal * Decimal(rng.choice(["0.05", "0.10"])), dec)

    total = subtotal + tax + (service or Decimal("0")) - (discount or Decimal("0"))
    total = _q(total, dec)

    data = {
        "store_name": store,
        "store_address": address,
        "store_phone": phone,
        "date": d.isoformat(),
        "time": t.strftime("%H:%M"),
        "currency": locale.currency,
        "items": items,
        "subtotal": subtotal,
        "tax": tax,
        "service_charge": service,
        "discount": discount,
        "total": total,
        "payment_method": rng.choice(["cash", "card", "card", "mobile"]),
    }
    return GeneratedReceipt(data=_stringify_money(data), locale_code=locale.code)


def _rand_decimal(rng: random.Random, lo: Decimal, hi: Decimal) -> Decimal:
    f = rng.random()
    return lo + (hi - lo) * Decimal(str(f))


def _fake_phone(rng: random.Random, locale: Locale) -> str:
    if locale.code == "ID":
        return "0" + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return f"({rng.randint(200,989)}) {rng.randint(200,989)}-{rng.randint(1000,9999)}"


def _stringify_money(data: dict) -> dict:
    """Convert Decimals to strings for clean JSON ground truth (avoids float
    drift). The schema coerces them back to Decimal on load."""
    def conv(v):
        return str(v) if isinstance(v, Decimal) else v

    out = dict(data)
    for k in ("subtotal", "tax", "service_charge", "discount", "total"):
        if out.get(k) is not None:
            out[k] = conv(out[k])
    out["items"] = [
        {kk: conv(vv) for kk, vv in it.items()} for it in out["items"]
    ]
    return out