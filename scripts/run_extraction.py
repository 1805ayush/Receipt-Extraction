from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running as `python scripts/run_extraction.py` or `-m scripts...`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from pipeline.extract import extract


def _row_iter(manifest_path: Path):
    with manifest_path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _serialize(result) -> dict:
    """ExtractionResult -> plain dict for on-disk JSON."""
    return {
        "doc_id": result.doc_id,
        "backend": result.backend,
        "receipt": (
            result.receipt.model_dump(mode="json") if result.receipt else None
        ),
        "raw_samples": result.raw_samples,
        "attempts": result.attempts,
        "error": result.error,
        "last_raw_text": result.last_raw_text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run extraction over a manifest.")
    ap.add_argument("--manifest", type=Path, default=config.SYNTHETIC_MANIFEST)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="cap number of docs")
    ap.add_argument("--fresh", action="store_true", help="ignore existing results")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="seconds between calls (RPM throttling)")
    args = ap.parse_args()

    if not args.manifest.exists():
        print(f"manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    out_dir = config.ROOT / "results" / args.manifest.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(_row_iter(args.manifest))
    if args.limit:
        rows = rows[: args.limit]

    n_ok = n_err = n_skip = 0
    t0 = time.time()

    for i, row in enumerate(rows, 1):
        doc_id = row["doc_id"]
        out_path = out_dir / f"{doc_id}.json"

        if out_path.exists() and not args.fresh:
            n_skip += 1
            continue

        img_path = config.ROOT / row["image_path"]

        try:
            result = extract(
                image_path=img_path,
                doc_id=doc_id,
                n_samples=args.n_samples,
                max_retries=args.max_retries,
            )
            out_path.write_text(json.dumps(_serialize(result), indent=2))
            if result.receipt is None:
                n_err += 1
                status = "ERR"
            else:
                n_ok += 1
                status = "ok "
        except Exception as e:
            n_err += 1
            status = "EX "
            out_path.write_text(json.dumps({
                "doc_id": doc_id, "receipt": None, "error": f"exception: {e}",
                "raw_samples": [], "attempts": 0, "backend": "",
            }, indent=2))

        elapsed = time.time() - t0
        rate = (i - n_skip) / elapsed if elapsed > 0 else 0
        print(
            f"[{i:3d}/{len(rows)}] {status} {doc_id:30s} "
            f"({rate:.2f} req/s, ok={n_ok} err={n_err} skip={n_skip})"
        )

        if args.sleep:
            time.sleep(args.sleep)

    print(f"\nDone. ok={n_ok} err={n_err} skip={n_skip} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())