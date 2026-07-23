from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from confidence.signals import (
    arithmetic_agreement,
    field_omission,
    currency_sanity,
    arithmetic_coverage,
)
from pipeline.extract import ExtractionResult
from schema import Receipt

_DOC_LEVEL_ARITH_PENALTY = 0.15
_REVIEW_THRESHOLD_DEFAULT = 0.7

@dataclass
class FieldConfidence:
    field: str
    value: Any
    confidence: float           # raw, uncalibrated [0,1]
    signals: dict = field(default_factory=dict)
    needs_review: bool = False

@dataclass
class ScoredReceipt:
    doc_id: str
    fields: list[FieldConfidence]
    doc_coverage: float          # arithmetic_coverage: how much did we verify?
    doc_arith_ok: bool           # did *any* arithmetic check fail?

    def review_fields(self) -> list[FieldConfidence]:
        return [f for f in self.fields if f.needs_review]
    
_HEADER_FIELDS = [
    "store_name", "store_address", "store_phone",
    "date", "time", "currency", "payment_method",
]
_TOTALS_FIELDS = ["subtotal", "tax", "service_charge", "discount", "total"]

def _combine(*signal_scores: Optional[float]) -> Optional[float]:
    present = [s for s in signal_scores if s is not None]
    if not present:
        return None
    return sum(present) / len(present)

def score(
    result: ExtractionResult,
    source: str = "synthetic",
    review_threshold: float = _REVIEW_THRESHOLD_DEFAULT,
) -> Optional[ScoredReceipt]:
    if result.receipt is None:
        return None

    r = result.receipt
    arith = arithmetic_agreement(r)
    omit = field_omission(r, source=source)
    curr = currency_sanity(r)
    coverage = arithmetic_coverage(r)
    arith_report = r.arithmetic_report()
    doc_penalty = 0.0 if arith_report.all_ok() else _DOC_LEVEL_ARITH_PENALTY

    dumped = r.model_dump(mode="json")
    fields: list[FieldConfidence] = []

    # --- header + totals fields ---
    for f in _HEADER_FIELDS + _TOTALS_FIELDS:
        value = dumped.get(f)
        sig_arith = arith.get(f)
        sig_omit = omit.get(f) if value in (None, "") else None

        sig_curr = curr.get(f) if f == "currency" else None
        combined = _combine(sig_arith, sig_omit, sig_curr)
        if combined is None:
            confidence = None
        else:
            confidence = max(0.0, combined - doc_penalty)

        fields.append(FieldConfidence(
            field=f,
            value=value,
            confidence=confidence if confidence is not None else 0.5,
            signals={
                "arithmetic": sig_arith,
                "omission": sig_omit,
                "currency": sig_curr,
                "doc_penalty": doc_penalty,
                "combined_raw": combined,
            },
            needs_review=(confidence is not None and confidence < review_threshold),
        ))

    # --- line items (one FieldConfidence per item.total_price) ---
    for i, item in enumerate(r.items):
        key = f"items[{i}].total_price"
        sig_arith = arith.get(key)
        combined = sig_arith  # only arithmetic speaks about line items today
        if combined is None:
            confidence = 0.5
            raw = None
        else:
            raw = combined
            confidence = max(0.0, combined - doc_penalty)

        fields.append(FieldConfidence(
            field=key,
            value=str(item.total_price),
            confidence=confidence,
            signals={"arithmetic": sig_arith, "doc_penalty": doc_penalty,
                     "combined_raw": raw},
            needs_review=(raw is not None and confidence < review_threshold),
        ))

    return ScoredReceipt(
        doc_id=result.doc_id,
        fields=fields,
        doc_coverage=coverage,
        doc_arith_ok=arith_report.all_ok(),
    )