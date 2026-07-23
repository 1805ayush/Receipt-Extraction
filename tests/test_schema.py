from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from schema import Receipt, LineItem
from synth.generator import make_doc

def test_money_coercion_us():
    r = Receipt(store_name="X", total="$1,234.56")
    assert r.total == Decimal("1234.56")


def test_money_coercion_idr():
    r = Receipt(store_name="X", total="Rp 75000")
    assert r.total == Decimal("75000")

def test_money_coercion_euro_style():
    r = Receipt(store_name="X", total="1.234,56")
    assert r.total == Decimal("1234.56")


def test_arithmetic_report_flags_bad_line():
    r = Receipt(
        store_name="X",
        items=[LineItem(name="a", quantity=2, unit_price="5.00", total_price="11.00")],
        subtotal="11.00",
        total="11.00",
    )
    rep = r.arithmetic_report()
    assert not rep.all_ok()
    assert any("line[0]" in f.name for f in rep.failures())

def test_arithmetic_report_passes_consistent():
    r = Receipt(
        store_name="X",
        items=[LineItem(name="a", quantity=2, unit_price="5.00", total_price="10.00")],
        subtotal="10.00",
        tax="0.00",
        total="10.00",
    )
    assert r.is_arithmetically_consistent()


def test_extra_fields_forbidden():
    with pytest.raises(Exception):
        Receipt(store_name="X", total="1.00", bogus_field=123)

@pytest.mark.parametrize("difficulty", [0, 1, 2, 3])
@pytest.mark.parametrize("locale", ["US", "ID"])
def test_generator_produces_valid_consistent_receipts(difficulty, locale):
    doc = make_doc(seed=123, difficulty=difficulty, locale_code=locale)
    receipt = Receipt(**doc.ground_truth)  # must validate structurally
    assert receipt.is_arithmetically_consistent(), (
        f"{doc.doc_id}: " + str(receipt.arithmetic_report().failures())
    )
    assert doc.image.width > 100 and doc.image.height > 100


def test_generator_is_deterministic():
    a = make_doc(seed=999, difficulty=2, locale_code="US")
    b = make_doc(seed=999, difficulty=2, locale_code="US")
    assert a.ground_truth == b.ground_truth

import pytest
from decimal import Decimal
from schema import Receipt


@pytest.mark.parametrize("raw,want", [
    ("60.000",     Decimal("60000")),    # IDR-style thousands (the CORD case)
    ("60.00",      Decimal("60.00")),    # US decimal
    ("60.0",       Decimal("60.0")),     # US decimal one digit
    ("60.5",       Decimal("60.5")),     # US decimal
    ("1.234.567",  Decimal("1234567")),  # multi-period thousands
    ("12.50",      Decimal("12.50")),    # US price
    ("1234",       Decimal("1234")),     # plain int
    ("1,234",      Decimal("1234")),     # US thousands
    ("1,234.56",   Decimal("1234.56")),  # US mixed
    ("1.234,56",   Decimal("1234.56")),  # European
])
def test_money_coercion_idr_thousands_fix(raw, want):
    r = Receipt(store_name="X", total=raw)
    assert r.total == want, f"raw={raw!r} got={r.total} want={want}"

from benchmark.metrics import (
    expected_calibration_error, brier_score,
    reliability_bins, summary,
)


def test_ece_perfect_calibration():
    # 5 predictions at conf=0.8, exactly 4/5 correct -> ECE = 0
    pairs = [(0.8, True), (0.8, True), (0.8, True), (0.8, True), (0.8, False)]
    assert expected_calibration_error(pairs, bins=10) == pytest.approx(0.0)


def test_ece_max_miscalibration():
    # All predictions at conf=1.0 but all wrong -> ECE = 1.0
    pairs = [(1.0, False)] * 10
    assert expected_calibration_error(pairs, bins=10) == pytest.approx(1.0)


def test_ece_partial_miscalibration():
    # 10 predictions at conf=0.9, 5 correct (accuracy=0.5)
    # ECE = 1.0 * |0.9 - 0.5| = 0.4
    pairs = [(0.9, True)] * 5 + [(0.9, False)] * 5
    assert expected_calibration_error(pairs, bins=10) == pytest.approx(0.4)


def test_brier_all_correct_and_confident():
    pairs = [(1.0, True)] * 20
    assert brier_score(pairs) == pytest.approx(0.0)


def test_brier_confidently_wrong_worse_than_uncertain():
    confidently_wrong = brier_score([(0.9, False)] * 10)
    uncertain_wrong  = brier_score([(0.5, False)] * 10)
    assert confidently_wrong > uncertain_wrong


def test_reliability_bins_partition_totals():
    # Total count across bins should equal input length.
    pairs = [(0.15, True), (0.35, False), (0.75, True), (0.99, True), (0.0, False)]
    bins = reliability_bins(pairs, bins=10)
    assert sum(b.count for b in bins) == len(pairs)


def test_reliability_bin_last_includes_1_0():
    # conf=1.0 must land in the last bucket, not overflow.
    bins = reliability_bins([(1.0, True)], bins=10)
    assert bins[-1].count == 1


def test_summary_shape():
    s = summary([(0.9, True), (0.9, False), (0.1, False)], bins=10)
    assert s["n"] == 3
    assert 0.0 <= s["accuracy"] <= 1.0
    assert 0.0 <= s["ece"] <= 1.0
    assert 0.0 <= s["brier"] <= 1.0


def test_rejects_out_of_range_confidence():
    with pytest.raises(ValueError):
        expected_calibration_error([(1.5, True)])


def test_empty_input_returns_zero_not_error():
    assert expected_calibration_error([]) == 0.0
    assert brier_score([]) == 0.0
