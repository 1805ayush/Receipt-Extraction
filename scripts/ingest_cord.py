from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from adapters.cord import cord_record_to_receipt

CORD_SCORABLE_FIELDS = [
    "total", "subtotal", "tax", "discount",
    "items.count", "items.line_name", "items.line_total",
]

def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest CORD to the shared manifest.")
    ap.add_argument("--split", default="test", choices=["test", "validation", "train"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fresh", action="store_true",
                    help="drop existing CORD rows from manifest first")
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets", file=sys.stderr)
        return 1
    
    config.ensure_dirs()

    ds = load_dataset("naver-clova-ix/cord-v2", split=args.split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    # If --fresh, remove existing CORD rows from the manifest so we can re-run.
    existing_rows = []
    if config.SYNTHETIC_MANIFEST.exists():
        with config.SYNTHETIC_MANIFEST.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if args.fresh and row.get("source") == "cord":
                    # also delete the file so re-ingest starts clean
                    for k in ("image_path", "ground_truth_path"):
                        p = config.ROOT / row.get(k, "")
                        if p.exists() and p.is_file():
                            p.unlink()
                    continue
                existing_rows.append(row)

    new_rows = []
    n_ok = n_skip_no_total = n_skip_adapter_fail = 0

    for i, rec in enumerate(ds):
        raw_gt = json.loads(rec["ground_truth"])
        gt_parse = raw_gt.get("gt_parse")
        if gt_parse is None:
            n_skip_adapter_fail += 1
            continue

        receipt = cord_record_to_receipt(gt_parse)
        if receipt is None:
            n_skip_no_total += 1
            continue

        doc_id = f"cord_{args.split}_{i:04d}"
        img_path = config.REAL_IMAGES / f"{doc_id}.png"
        gt_path = config.REAL_GT / f"{doc_id}.json"

        # Save image (PIL Image from HF datasets)
        rec["image"].convert("RGB").save(img_path)

        # Save adapted ground truth (schema-shaped, not CORD-shaped)
        gt_dict = receipt.model_dump(mode="json")
        gt_path.write_text(json.dumps(gt_dict, indent=2))

        arith_ok = receipt.is_arithmetically_consistent()

        new_rows.append({
            "doc_id": doc_id,
            "source": "cord",
            "image_path": str(img_path.relative_to(config.ROOT)),
            "ground_truth_path": str(gt_path.relative_to(config.ROOT)),
            "difficulty": None,           # CORD doesn't have a difficulty knob
            "locale": "ID",
            "n_items": len(receipt.items),
            "scorable_fields": CORD_SCORABLE_FIELDS,
            "arith_ok": arith_ok,         # useful signal for Phase 3
            "ground_truth": gt_dict,
        })
        n_ok += 1

    SYNTHETIC_SCORABLE = [
        "store_name", "store_address", "store_phone", "date", "time",
        "currency", "payment_method",
        "subtotal", "tax", "service_charge", "discount", "total",
        "items.count", "items.line_name", "items.line_total",
    ]
    for row in existing_rows:
        row.setdefault("source", "synthetic")
        row.setdefault("scorable_fields", SYNTHETIC_SCORABLE)

    all_rows = existing_rows + new_rows
    with config.SYNTHETIC_MANIFEST.open("w") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")

    print(f"CORD ingest done ({args.split}):")
    print(f"  ok:                    {n_ok}")
    print(f"  skipped (no total):    {n_skip_no_total}")
    print(f"  skipped (adapter):     {n_skip_adapter_fail}")
    print(f"  arith consistent:      {sum(1 for r in new_rows if r['arith_ok'])} / {n_ok}")
    print(f"  manifest size:         {len(all_rows)} rows total")
    print(f"  ({len(existing_rows)} existing + {len(new_rows)} new)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())