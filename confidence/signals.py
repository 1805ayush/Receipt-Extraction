from __future__ import annotations

from decimal import Decimal
from typing import Optional

from schema import Receipt

_CHECK_FIELDS: dict[str, list[str]] = {
    "items_sum==subtotal":        ["subtotal"],
    "subtotal+tax+svc-disc==total": ["subtotal", "tax", "service_charge", "discount", "total"],
}


def arithmetic_agreement(receipt: Receipt) -> dict[str, float]:
    contributions: dict[str, list[float]] = {}

    def add(field: str, value: float) -> None:
        contributions.setdefault(field, []).append(value)

    report = receipt.arithmetic_report()
    for check in report.checks:
        # Line-item check: name is "line[i]:<truncated name>"
        if check.name.startswith("line["):
            try:
                idx = int(check.name.split("[", 1)[1].split("]", 1)[0])
            except (IndexError, ValueError):
                continue
            score = 1.0 if check.ok else 0.0
            for f in (f"items[{idx}].unit_price",
                      f"items[{idx}].quantity",
                      f"items[{idx}].total_price"):
                add(f, score)
            continue

        fields = _CHECK_FIELDS.get(check.name)
        if not fields:
            continue
        score = 1.0 if check.ok else 0.0
        for f in fields:
            add(f, score)

    return {f: sum(vs) / len(vs) for f, vs in contributions.items() if vs}

_PRIOR_PRESENCE = {
    "cord": {
        "subtotal": 0.65,
        "tax": 0.43,
        "service_charge": 0.10,
        "discount": 0.06,
        "store_address": 0.0,   # CORD never has these -> omission is expected
        "store_phone": 0.0,
        "date": 0.0,
        "time": 0.0,
    },
    "synthetic": {
        "subtotal": 1.0,        # synthetic ALWAYS has these
        "tax": 1.0,
        "service_charge": 0.48, # ID locale only (~half of synthetic)
        "discount": 0.15,
        "store_address": 1.0,
        "store_phone": 1.0,
        "date": 1.0,
        "time": 1.0,
    },
}

def field_omission(receipt: Receipt, source: str = "synthetic") -> dict[str, float]:
    priors = _PRIOR_PRESENCE.get(source, _PRIOR_PRESENCE["synthetic"])
    out: dict[str, float] = {}
    d = receipt.model_dump(mode="json")
    for field, prior in priors.items():
        value = d.get(field)
        if value is None or value == "":
            out[field] = 1.0 - prior
    return out

def arithmetic_coverage(receipt: Receipt) -> float:
    covered_fields: set[str] = set()
    report = receipt.arithmetic_report()
    for check in report.checks:
        if check.name.startswith("line["):
            continue
        for f in _CHECK_FIELDS.get(check.name, []):
            covered_fields.add(f)

    # Denominator: totals fields that are present on this receipt.
    d = receipt.model_dump(mode="json")
    present = [
        f for f in ("subtotal", "tax", "service_charge", "discount", "total")
        if d.get(f) is not None
    ]
    if not present:
        return 0.0
    return len(covered_fields & set(present)) / len(present)

_MAGNITUDE_BOUNDS = {
    # currency: (lo, hi) plausible total on a single-visit receipt
    "USD": (Decimal("0.5"), Decimal("2000")),
    "EUR": (Decimal("0.5"), Decimal("2000")),
    "GBP": (Decimal("0.5"), Decimal("2000")),
    "IDR": (Decimal("2000"), Decimal("10000000")),
    "JPY": (Decimal("100"), Decimal("500000")),
    # unknown currencies get no penalty
}


def currency_sanity(receipt: Receipt) -> dict[str, float]:
    """Confidence in the `currency` claim based on total magnitude.

    A $60,000 restaurant receipt is nearly-certainly IDR mislabeled as USD.
    An IDR 5.00 receipt is nearly-certainly USD mislabeled as IDR.
    """
    currency = str(receipt.currency).upper() if receipt.currency else None
    total = receipt.total
    if not currency or total is None:
        return {}
    bounds = _MAGNITUDE_BOUNDS.get(currency)
    if bounds is None:
        return {}  # unknown currency, no opinion
    lo, hi = bounds
    if lo <= total <= hi:
        return {"currency": 1.0}
    # Out of range -> confidence in the currency claim is low.
    # Grade how far out: 1 order of magnitude off -> ~0.3, 2+ -> ~0.0.
    if total < lo:
        ratio = float(total / lo) if lo > 0 else 0.0
    else:
        ratio = float(lo / total) if total > 0 else 0.0   # inverted for hi side
        ratio = float(hi / total) if total > 0 else 0.0
    ratio = max(0.0, min(1.0, ratio))
    return {"currency": ratio * 0.5}