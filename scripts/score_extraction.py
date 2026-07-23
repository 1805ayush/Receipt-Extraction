from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

MONEY_TOL = Decimal("0.02")

SCALAR_FIELDS = [
    "store_name", "store_address", "store_phone",
    "date", "time", "currency", "payment_method",
    "subtotal", "tax", "service_charge", "discount", "total",
]

MONEY_FIELDS = {"subtotal", "tax", "service_charge", "discount", "total"}

def _norm_str(v: Any) -> str:
    if v is None:
        return ""
    s = " ".join(str(v).strip().split()).lower()
    if len(s) == 8 and s.count(":") == 2 and s.endswith(":00"):
        s = s[:5]
    return s

def _as_decimal(v: Any) -> Optional[Decimal]:
    if v is None:
        return None
    from schema import _to_decimal   # local import to avoid cycles
    result = _to_decimal(v)
    return result if isinstance(result, Decimal) else None
    
def _money_match(pred: Any, gt: Any) -> Optional[bool]:
    if pred is None and gt is None:
        return None
    pd, gd = _as_decimal(pred), _as_decimal(gt)
    if pd is None or gd is None:
        return False
    return abs(pd - gd) <= MONEY_TOL


def _scalar_match(field: str, pred: Any, gt: Any) -> Optional[bool]:
    if field in MONEY_FIELDS:
        return _money_match(pred, gt)
    # Both missing -> no signal.
    if (pred is None or pred == "") and (gt is None or gt == ""):
        return None
    return _norm_str(pred) == _norm_str(gt)

def _align_items(pred_items: list, gt_items: list) -> list[tuple[dict, dict]]:
    used = set()
    pairs = []
    for gi in gt_items:
        gname = _norm_str(gi.get("name"))
        best_j, best_score = None, -1
        for j, pi in enumerate(pred_items):
            if j in used:
                continue
            pname = _norm_str(pi.get("name"))
            # simple char-overlap score, good enough for our name pool
            score = len(set(gname) & set(pname))
            if score > best_score:
                best_score = score
                best_j = j
        if best_j is not None:
            used.add(best_j)
            pairs.append((pred_items[best_j], gi))
        else:
            pairs.append(({}, gi))
    return pairs

def score_doc(pred_receipt: Optional[dict], gt: dict) -> dict:
    field_scores: dict[str, Optional[bool]] = {}

    if pred_receipt is None:
        # Total failure - every field counts as wrong.
        for f in SCALAR_FIELDS:
            field_scores[f] = False
        field_scores["items.count"] = False
        field_scores["items.line_name"] = False
        field_scores["items.line_total"] = False
        return field_scores

    for f in SCALAR_FIELDS:
        field_scores[f] = _scalar_match(f, pred_receipt.get(f), gt.get(f))

    # Item-level: count match + per-line name/total.
    pred_items = pred_receipt.get("items") or []
    gt_items = gt.get("items") or []
    field_scores["items.count"] = (len(pred_items) == len(gt_items))

    pairs = _align_items(pred_items, gt_items)
    name_hits = sum(
        1 for p, g in pairs
        if _norm_str(p.get("name")) == _norm_str(g.get("name"))
    )
    total_hits = sum(
        1 for p, g in pairs
        if _money_match(p.get("total_price"), g.get("total_price")) is True
    )
    field_scores["items.line_name"] = (
        (name_hits / len(pairs)) if pairs else None
    )
    field_scores["items.line_total"] = (
        (total_hits / len(pairs)) if pairs else None
    )

    return field_scores

def _load_manifest(path: Path) -> dict[str, dict]:
    out = {}
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[row["doc_id"]] = row
    return out


def _agg(values: list) -> Optional[float]:
    numeric = [
        (1.0 if v is True else 0.0 if v is False else float(v))
        for v in values if v is not None
    ]
    if not numeric:
        return None
    return sum(numeric) / len(numeric)

def main() -> int:
    ap = argparse.ArgumentParser(description="Score extractions against ground truth.")
    ap.add_argument("--manifest", type=Path, default=config.SYNTHETIC_MANIFEST)
    ap.add_argument("--results", type=Path,
                    default=config.ROOT / "results" / "manifest")
    ap.add_argument("--worst", type=int, default=5,
                    help="show N worst-scoring docs for inspection")
    args = ap.parse_args()

    gt_by_id = _load_manifest(args.manifest)

    per_doc: list[dict] = []
    for doc_id, gt_row in gt_by_id.items():
        pred_path = args.results / f"{doc_id}.json"
        if not pred_path.exists():
            continue
        pred = json.loads(pred_path.read_text())
        gt = gt_row["ground_truth"]
        scores = score_doc(pred.get("receipt"), gt)
        scorable = gt_row.get("scorable_fields")
        if scorable is not None:
            scorable_set = set(scorable)
            scores = {k: v for k, v in scores.items() if k in scorable_set}

        per_doc.append({
            "doc_id": doc_id,
            "source": gt_row.get("source", "synthetic"),
            "difficulty": gt_row["difficulty"],
            "locale": gt_row["locale"],
            "scores": scores,
            "receipt_present": pred.get("receipt") is not None,
        })

    if not per_doc:
        print("no scored docs -- results dir empty?", file=sys.stderr)
        return 1

    # ---- overall ----
    all_fields = SCALAR_FIELDS + ["items.count", "items.line_name", "items.line_total"]

    def acc_across(rows: list[dict], field: str) -> tuple[Optional[float], int]:
        vals = [r["scores"].get(field) for r in rows]
        return _agg(vals), sum(1 for v in vals if v is not None)

    print(f"\n=== Overall (n={len(per_doc)}) ===")
    print(f"{'field':<22} {'accuracy':>10}  {'n':>5}")
    for f in all_fields:
        a, n = acc_across(per_doc, f)
        pct = "  n/a  " if a is None else f"{a*100:6.1f}%"
        print(f"{f:<22} {pct:>10}  {n:>5}")

    # ---- by difficulty ----
    print("\n=== By difficulty (line_total accuracy) ===")
    for d in [0, 1, 2, 3]:
        rows = [r for r in per_doc if r["difficulty"] == d]
        if not rows:
            continue
        a_total, _ = acc_across(rows, "total")
        a_line, _ = acc_across(rows, "items.line_total")
        a_name, _ = acc_across(rows, "store_name")
        print(f"  d{d} (n={len(rows):3d}): "
              f"total={_fmt(a_total)}  "
              f"line_total={_fmt(a_line)}  "
              f"store_name={_fmt(a_name)}")

    # ---- by locale ----
    print("\n=== By locale ===")
    for loc in ["US", "ID"]:
        rows = [r for r in per_doc if r["locale"] == loc]
        if not rows:
            continue
        a_total, _ = acc_across(rows, "total")
        a_line, _ = acc_across(rows, "items.line_total")
        a_store, _ = acc_across(rows, "store_name")
        print(f"  {loc} (n={len(rows):3d}): "
              f"total={_fmt(a_total)}  "
              f"line_total={_fmt(a_line)}  "
              f"store_name={_fmt(a_store)}")
        
    print("\n=== By source ===")
    for src in ["synthetic", "cord"]:
        rows = [r for r in per_doc if r["source"] == src]
        if not rows:
            continue
        a_total, _   = acc_across(rows, "total")
        a_sub, _     = acc_across(rows, "subtotal")
        a_tax, _     = acc_across(rows, "tax")
        a_line, _    = acc_across(rows, "items.line_total")
        a_count, _   = acc_across(rows, "items.count")
        print(f"  {src:9s} (n={len(rows):3d}): "
              f"total={_fmt(a_total)}  "
              f"subtotal={_fmt(a_sub)}  "
              f"tax={_fmt(a_tax)}  "
              f"line_total={_fmt(a_line)}  "
              f"item_count={_fmt(a_count)}")

    # ---- worst docs ----
    def doc_score(r: dict) -> float:
        vals = [v for v in r["scores"].values() if v is not None]
        vals = [(1.0 if v is True else 0.0 if v is False else float(v)) for v in vals]
        return sum(vals) / len(vals) if vals else 0.0

    worst = sorted(per_doc, key=doc_score)[: args.worst]
    print(f"\n=== {len(worst)} worst-scoring docs ===")
    for r in worst:
        s = r["scores"]
        wrong = [f for f, v in s.items() if v is False or (isinstance(v, float) and v < 0.5)]
        print(f"  {r['doc_id']:32s} d{r['difficulty']} {r['locale']} "
              f"score={doc_score(r):.2f}  wrong={wrong[:5]}")

    return 0


def _fmt(a: Optional[float]) -> str:
    return "  n/a " if a is None else f"{a*100:5.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())