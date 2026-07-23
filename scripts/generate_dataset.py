from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Allow running as `python scripts/generate_dataset.py` or `-m scripts...`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from schema import Receipt
from synth.generator import make_doc

# Difficulty distributions. "balanced" gives a spread for calibration work;
# "realistic" skews toward mild degradation with a hard tail.
DIFFICULTY_MIXES = {
    "clean": [1.0, 0.0, 0.0, 0.0],
    "balanced": [0.25, 0.25, 0.25, 0.25],
    "realistic": [0.15, 0.45, 0.30, 0.10],
}

def _pick_difficulty(rng: random.Random, mix: list[float]) -> int:
    return rng.choices([0, 1, 2, 3], weights=mix, k=1)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic receipts.")
    ap.add_argument("--n", type=int, default=200, help="number of receipts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--difficulty-mix",
        choices=list(DIFFICULTY_MIXES),
        default="realistic",
    )
    ap.add_argument(
        "--locale",
        choices=["US", "ID", "mixed"],
        default="mixed",
        help="restrict to one locale or mix both",
    )
    ap.add_argument("--fresh", action="store_true", help="wipe existing synthetic data")
    args = ap.parse_args()

    config.ensure_dirs()
    mix = DIFFICULTY_MIXES[args.difficulty_mix]
    master = random.Random(args.seed)

    if args.fresh:
        for p in config.SYNTHETIC_IMAGES.glob("*.png"):
            p.unlink()
        for p in config.SYNTHETIC_GT.glob("*.json"):
            p.unlink()
        if config.SYNTHETIC_MANIFEST.exists():
            config.SYNTHETIC_MANIFEST.unlink()

    rows = []
    by_diff = {0: 0, 1: 0, 2: 0, 3: 0}
    by_locale = {"US": 0, "ID": 0}

    for i in range(args.n):
        difficulty = _pick_difficulty(master, mix)
        locale_code = None if args.locale == "mixed" else args.locale
        doc_seed = master.randint(0, 2**31 - 1)

        doc = make_doc(seed=doc_seed, difficulty=difficulty, locale_code=locale_code)

        # Validate ground truth against the schema (must always pass).
        receipt = Receipt(**doc.ground_truth)
        report = receipt.arithmetic_report()
        if not report.all_ok():
            raise AssertionError(
                f"Generator produced inconsistent receipt {doc.doc_id}: "
                f"{[f.detail for f in report.failures()]}"
            )

        img_path = config.SYNTHETIC_IMAGES / f"{doc.doc_id}.png"
        gt_path = config.SYNTHETIC_GT / f"{doc.doc_id}.json"
        doc.image.save(img_path)
        gt_path.write_text(json.dumps(doc.ground_truth, indent=2))

        row = {
            "doc_id": doc.doc_id,
            "image_path": str(img_path.relative_to(config.ROOT)),
            "ground_truth_path": str(gt_path.relative_to(config.ROOT)),
            "difficulty": doc.difficulty,
            "locale": doc.locale_code,
            "n_items": len(doc.ground_truth["items"]),
            "ground_truth": doc.ground_truth,
        }
        rows.append(row)
        by_diff[difficulty] += 1
        by_locale[doc.locale_code] += 1

    with config.SYNTHETIC_MANIFEST.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    print(f"Generated {len(rows)} receipts -> {config.SYNTHETIC_MANIFEST}")
    print(f"  by difficulty: {by_diff}")
    print(f"  by locale:     {by_locale}")
    print(f"  images:        {config.SYNTHETIC_IMAGES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())