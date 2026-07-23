from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from confidence.score import score
from pipeline.extract import ExtractionResult
from schema import Receipt


def _load_extraction(path: Path) -> ExtractionResult:
    """Rehydrate an ExtractionResult from disk."""
    d = json.loads(path.read_text())
    receipt = Receipt(**d["receipt"]) if d.get("receipt") else None
    return ExtractionResult(
        doc_id=d["doc_id"],
        receipt=receipt,
        raw_samples=d.get("raw_samples", []),
        attempts=d.get("attempts", 0),
        error=d.get("error"),
        backend=d.get("backend", ""),
        last_raw_text=d.get("last_raw_text"),
    )


def _load_manifest_index(path: Path) -> dict[str, dict]:
    """doc_id -> manifest row, for source + scorable_fields lookup."""
    out: dict[str, dict] = {}
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[row["doc_id"]] = row
    return out

def _serialize_scored(sr) -> dict:
    """ScoredReceipt -> plain dict for on-disk JSON."""
    return {
        "doc_id": sr.doc_id,
        "doc_coverage": sr.doc_coverage,
        "doc_arith_ok": sr.doc_arith_ok,
        "fields": [
            {
                "field": fc.field,
                "value": fc.value,
                "confidence": fc.confidence,
                "signals": fc.signals,
                "needs_review": fc.needs_review,
            }
            for fc in sr.fields
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Score confidence over extractions.")
    ap.add_argument("--manifest", type=Path, default=config.SYNTHETIC_MANIFEST)
    ap.add_argument("--results", type=Path,
                    default=config.ROOT / "results" / "manifest")
    ap.add_argument("--out-dir", type=Path,
                    default=config.ROOT / "results" / "confidence")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", action="store_true",
                    help="print each scored doc as it's processed")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest_index(args.manifest)

    result_files = sorted(args.results.glob("*.json"))
    if args.limit:
        result_files = result_files[: args.limit]

    n_scored = n_skipped_no_receipt = n_skipped_no_manifest = 0
    review_by_source: dict[str, list[int]] = {}
    conf_by_source: dict[str, list[float]] = {}

    for path in result_files:
        result = _load_extraction(path)
        row = manifest.get(result.doc_id)
        if row is None:
            n_skipped_no_manifest += 1
            continue

        source = row.get("source", "synthetic")
        sr = score(result, source=source)
        if sr is None:
            n_skipped_no_receipt += 1
            continue

        out_path = args.out_dir / f"{result.doc_id}.json"
        out_path.write_text(json.dumps(_serialize_scored(sr), indent=2))
        n_scored += 1

        n_review = sum(1 for fc in sr.fields if fc.needs_review)
        review_by_source.setdefault(source, []).append(n_review)
        # Track avg confidence per doc (excluding None-valued fields).
        confs = [fc.confidence for fc in sr.fields if fc.confidence is not None]
        if confs:
            conf_by_source.setdefault(source, []).append(sum(confs) / len(confs))

        if args.show:
            print(f"{result.doc_id:32s} source={source:9s} "
                  f"coverage={sr.doc_coverage:.2f} "
                  f"arith_ok={sr.doc_arith_ok!s:5s} review={n_review}")

    print(f"\nDone. scored={n_scored}  "
          f"skipped(no receipt)={n_skipped_no_receipt}  "
          f"skipped(no manifest)={n_skipped_no_manifest}")
    print(f"outputs -> {args.out_dir}\n")

    print("=== Review-flagged fields per doc, by source ===")
    for src, counts in sorted(review_by_source.items()):
        n = len(counts)
        avg = sum(counts) / n if n else 0
        max_r = max(counts) if counts else 0
        pct_docs_flagged = sum(1 for c in counts if c > 0) / n * 100 if n else 0
        print(f"  {src:9s} (n={n:3d}): "
              f"avg={avg:.2f} flagged/doc  "
              f"max={max_r}  "
              f"{pct_docs_flagged:.0f}% of docs have >=1 flag")

    print("\n=== Average per-doc confidence, by source ===")
    for src, confs in sorted(conf_by_source.items()):
        n = len(confs)
        avg = sum(confs) / n if n else 0
        lo = min(confs) if confs else 0
        print(f"  {src:9s} (n={n:3d}): avg={avg:.3f}  min={lo:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())