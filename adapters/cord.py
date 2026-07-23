from __future__ import annotations

import re
from decimal import Decimal
from typing import Optional

from schema import Receipt


_CENTS_STRIP = re.compile(r"[.,\s]")

def _price_to_idr(raw) -> Optional[Decimal]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Handle leading '-' (discount lines) explicitly.
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    s = _CENTS_STRIP.sub("", s)
    if not s.isdigit():
        return None
    d = Decimal(s)
    return -d if neg else d

def _quantity_to_int(raw) -> Decimal:
    if raw is None:
        return Decimal(1)
    m = re.search(r"\d+", str(raw))
    return Decimal(m.group()) if m else Decimal(1)

def _menu_to_items(menu) -> list[dict]:
    if menu is None:
        return []
    if isinstance(menu, dict):
        menu = [menu]

    items = []
    for m in menu:
        if not isinstance(m, dict):
            continue
        name = str(m.get("nm") or "").strip()
        if not name:
            continue

        line_total = _price_to_idr(m.get("price") or m.get("itemsubtotal"))
        unit_price = _price_to_idr(m.get("unitprice"))
        qty = _quantity_to_int(m.get("cnt"))

        if line_total is None:
            if unit_price is not None:
                line_total = unit_price * qty
            else:
                continue 

        items.append({
            "name": name,
            "quantity": qty,
            "unit_price": unit_price,
            "total_price": line_total,
        })
    return items

def cord_record_to_receipt(gt_parse: dict) -> Optional[Receipt]:
    total_block = gt_parse.get("total") or {}
    sub_block = gt_parse.get("sub_total") or {}

    total = _price_to_idr(total_block.get("total_price"))
    if total is None:
        return None

    items = _menu_to_items(gt_parse.get("menu"))

    subtotal = _price_to_idr(sub_block.get("subtotal_price"))
    tax = _price_to_idr(sub_block.get("tax_price"))
    discount = _price_to_idr(sub_block.get("discount_price"))
    if discount is not None and discount < 0:
        discount = -discount

    data = {
        "store_name": "CORD receipt",
        "currency": "IDR",
        "items": [
            {k: (str(v) if v is not None else None) for k, v in it.items()}
            for it in items
        ],
        "subtotal": str(subtotal) if subtotal is not None else None,
        "tax": str(tax) if tax is not None else None,
        "discount": str(discount) if discount is not None else None,
        "total": str(total),
    }
    try:
        return Receipt(**data)
    except Exception:
        return None