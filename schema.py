from __future__ import annotations

from datetime import date as Date, time as Time
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MONEY_TOLERANCE = Decimal("0.02")

def _to_decimal(v) -> Decimal:
    if isinstance(v, Decimal):
        return v
    if isinstance(v, (int, float)):
        return Decimal(str(v))
    if isinstance(v, str):
        s = v.strip().replace("$", "").replace("Rp", "").replace("USD", "").strip()
        s = s.replace(" ", "")
        if not s:
            return v  # let Pydantic reject empties
        # Heuristic for thousands vs decimal separators.
        if "," in s and "." in s:
            # Whichever separator is last is the decimal separator.
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        elif "," in s:
            # A lone comma with 3 trailing digits is a thousands separator.
            if len(s.split(",")[-1]) == 3:
                s = s.replace(",", "")
            else:
                s = s.replace(",", ".")
        elif "." in s:
            parts = s.split(".")
            if len(parts) > 2:
                s = s.replace(".", "")
            elif len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit():
                s = s.replace(".", "")
        try:
            return Decimal(s)
        except InvalidOperation:
            return v
    return v

class PaymentMethod(str, Enum):
    cash = "cash"
    card = "card"
    mobile = "mobile"
    voucher = "voucher"
    other = "other"
    unknown = "unknown"

class LineItem(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    name: str = Field(..., description="Item/menu name as printed")
    quantity: Decimal = Field(default=Decimal("1"), description="Units purchased")
    unit_price: Optional[Decimal] = Field(
        default=None, description="Price per unit before line total"
    )
    total_price: Decimal = Field(..., description="Line total (quantity * unit_price)")

    @field_validator("quantity","unit_price","total_price", mode = "before")
    @classmethod
    def _coerce_money(cls, v):
        return _to_decimal(v) if v is not None else v

    def line_discrepancy(self) -> Optional[Decimal]:
        if self.unit_price is None:
            return None
        expected = (self.quantity * self.unit_price).quantize(Decimal("0.01"))
        return abs(expected - self.total_price.quantize(Decimal("0.01")))

class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    store_name: str = Field(..., description="Merchant name")
    store_address: Optional[str] = Field(default=None)
    store_phone: Optional[str] = Field(default=None)

    date: Optional[Date] = Field(default=None, description="Transaction date")
    time: Optional[Time] = Field(default=None, description="Transaction time")
    currency: str = Field(default="USD", description="ISO-ish currency code")

    items: list[LineItem] = Field(default_factory=list)

    subtotal: Optional[Decimal] = Field(default=None)
    tax: Optional[Decimal] = Field(default=None)
    service_charge: Optional[Decimal] = Field(default=None)
    discount: Optional[Decimal] = Field(default=None)
    total: Decimal = Field(..., description="Final amount paid")

    payment_method: PaymentMethod = Field(default=PaymentMethod.unknown)

    @field_validator("subtotal", "tax", "service_charge", "discount", "total", mode="before")
    @classmethod
    def _coerce_money(cls, v):
        return _to_decimal(v) if v is not None else v
    
    def arithmetic_report(self) -> "ArithmeticReport":
        checks: list[Check] = []

        # 1. Each line: quantity * unit_price == total_price
        for i, item in enumerate(self.items):
            gap = item.line_discrepancy()
            if gap is not None:
                checks.append(
                    Check(
                        name=f"line[{i}]:{item.name[:20]}",
                        ok=gap <= MONEY_TOLERANCE,
                        detail=f"|qty*unit - total| = {gap}",
                    )
                )

        # 2. Sum of line totals == subtotal
        if self.subtotal is not None and self.items:
            items_sum = sum(
                (it.total_price for it in self.items), Decimal("0")
            ).quantize(Decimal("0.01"))
            gap = abs(items_sum - self.subtotal.quantize(Decimal("0.01")))
            checks.append(
                Check(
                    name="items_sum==subtotal",
                    ok=gap <= MONEY_TOLERANCE,
                    detail=f"items={items_sum} subtotal={self.subtotal} gap={gap}",
                )
            )

        # 3. subtotal + tax + service - discount == total
        base = self.subtotal if self.subtotal is not None else None
        if base is not None:
            computed = (
                base
                + (self.tax or Decimal("0"))
                + (self.service_charge or Decimal("0"))
                - (self.discount or Decimal("0"))
            ).quantize(Decimal("0.01"))
            gap = abs(computed - self.total.quantize(Decimal("0.01")))
            checks.append(
                Check(
                    name="subtotal+tax+svc-disc==total",
                    ok=gap <= MONEY_TOLERANCE,
                    detail=f"computed={computed} total={self.total} gap={gap}",
                )
            )

        return ArithmeticReport(checks=checks)

    def is_arithmetically_consistent(self) -> bool:
        return self.arithmetic_report().all_ok()

class Check(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class ArithmeticReport(BaseModel):
    checks: list[Check] = Field(default_factory=list)

    def all_ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def score(self) -> float:
        if not self.checks:
            return 1.0
        return sum(c.ok for c in self.checks) / len(self.checks)