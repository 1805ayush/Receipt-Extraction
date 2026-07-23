from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from benchmark.metrics import summary, reliability_bins
from scripts.score_extraction import score_doc


def _load_manifest_index(path: Path) -> dict[str, dict]:
    out = {}
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[row["doc_id"]] = row
    return out


def _field_is_correct(field: str, pred_receipt: dict, gt: dict) -> bool | None:
    """Reuse the scorer's per-field correctness call. None = no signal."""
    scores = score_doc(pred_receipt, gt)
    v = scores.get(field)
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, float):
        return v >= 0.5
    return None


def _has_real_signal(fc: dict) -> bool:
    """True if any non-default signal actually fired for this field.

    'Default' means arithmetic + omission + currency all returned None and
    we're seeing the fallback 0.5 confidence. If combined_raw is not None,
    at least one signal contributed a real value.
    """
    sigs = fc.get("signals", {})
    return sigs.get("combined_raw") is not None


def _pair_for_field(fc: dict, pred_receipt: dict, gt: dict,
                    scorable: set[str] | None) -> tuple[float, bool] | None:
    field = fc["field"]

    # Map "items[i].total_price" to the aggregate scorer key "items.line_total"
    scorer_field = field
    if field.startswith("items["):
        sub = field.split(".", 1)[1] if "." in field else ""
        scorer_field = {
            "total_price": "items.line_total",
            "name": "items.line_name",
        }.get(sub, None)
        if scorer_field is None:
            return None

    if scorable is not None and scorer_field not in scorable:
        return None

    correct = _field_is_correct(scorer_field, pred_receipt, gt)
    if correct is None:
        return None

    return (fc["confidence"], correct)


def _fmt(f: float) -> str:
    return f"{f:.3f}"


def _print_summary(title: str, pairs: list[tuple[float, bool]], bins: int) -> None:
    s = summary(pairs, bins=bins)
    print(f"  {title:26s} n={s['n']:>4}  acc={_fmt(s['accuracy'])}  "
          f"avg_conf={_fmt(s['avg_confidence'])}  "
          f"ECE={_fmt(s['ece'])}  Brier={_fmt(s['brier'])}")


def _print_reliability(title: str, pairs: list[tuple[float, bool]], bins: int) -> None:
    print(f"\nReliability diagram — {title}  (n={len(pairs)})")
    print(f"  {'bin':>10}  {'avg_conf':>9}  {'avg_acc':>9}  {'gap':>8}  {'count':>6}")
    for b in reliability_bins(pairs, bins=bins):
        if b.count == 0:
            continue
        gap = b.avg_confidence - b.avg_accuracy
        print(f"  {b.lo:.2f}-{b.hi:.2f}  {b.avg_confidence:>9.3f}  "
              f"{b.avg_accuracy:>9.3f}  {gap:>+8.3f}  {b.count:>6}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=config.SYNTHETIC_MANIFEST)
    ap.add_argument("--results", type=Path,
                    default=config.ROOT / "results" / "manifest")
    ap.add_argument("--confidence", type=Path,
                    default=config.ROOT / "results" / "confidence")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--reliability", action="store_true",
                    help="print reliability tables per slice")
    ap.add_argument("--figures", type=Path, default=None,
                    help="output dir for reliability PNGs (skip if not set)")
    args = ap.parse_args()

    manifest = _load_manifest_index(args.manifest)

    # (source, view) -> list of (confidence, is_correct)
    pairs_by: dict[tuple[str, str], list[tuple[float, bool]]] = {}
    # per-field breakdown
    pairs_by_field: dict[tuple[str, str, str], list[tuple[float, bool]]] = {}

    def add(source: str, view: str, field: str, pair: tuple[float, bool]) -> None:
        pairs_by.setdefault((source, view), []).append(pair)
        pairs_by_field.setdefault((source, view, field), []).append(pair)

    for conf_path in sorted(args.confidence.glob("*.json")):
        doc_id = conf_path.stem
        row = manifest.get(doc_id)
        if row is None:
            continue
        result_path = args.results / f"{doc_id}.json"
        if not result_path.exists():
            continue

        conf_d = json.loads(conf_path.read_text())
        result_d = json.loads(result_path.read_text())
        gt = row["ground_truth"]
        source = row.get("source", "synthetic")
        scorable = set(row["scorable_fields"]) if row.get("scorable_fields") else None
        pred_receipt = result_d.get("receipt")
        if pred_receipt is None:
            continue

        for fc in conf_d["fields"]:
            pair = _pair_for_field(fc, pred_receipt, gt, scorable)
            if pair is None:
                continue
            add(source, "all", fc["field"], pair)
            if _has_real_signal(fc):
                add(source, "signal", fc["field"], pair)

    # ---- headline summary ----
    print("=== Calibration summary ===")
    for source in ["synthetic", "cord"]:
        for view in ["all", "signal"]:
            key = (source, view)
            if key not in pairs_by:
                continue
            title = f"{source} · {view}"
            _print_summary(title, pairs_by[key], args.bins)
        print()

    # ---- per-field breakdown (signal view only; "all" per-field is very noisy) ----
    print("=== Per-field breakdown (signal-fired-only) ===")
    for source in ["synthetic", "cord"]:
        field_keys = sorted({
            fkey for (src, view, fkey) in pairs_by_field
            if src == source and view == "signal"
        })
        print(f"\n  --- {source} ---")
        for f in field_keys:
            pairs = pairs_by_field[(source, "signal", f)]
            if len(pairs) < 3:  # skip fields with too few for meaningful stats
                continue
            s = summary(pairs, bins=args.bins)
            print(f"    {f:26s} n={s['n']:>3}  "
                  f"acc={_fmt(s['accuracy'])}  "
                  f"avg_conf={_fmt(s['avg_confidence'])}  "
                  f"ECE={_fmt(s['ece'])}")

    # ---- optional reliability tables ----
    if args.reliability:
        for source in ["synthetic", "cord"]:
            for view in ["all", "signal"]:
                key = (source, view)
                if key in pairs_by:
                    _print_reliability(f"{source} · {view}", pairs_by[key], args.bins)

    # ---- reliability diagram figures ----
    if args.figures:
        from benchmark.calibration import reliability_diagram, side_by_side_reliability
        args.figures.mkdir(parents=True, exist_ok=True)

        # Per-slice individual diagrams
        for (source, view), pairs in pairs_by.items():
            if not pairs:
                continue
            out = args.figures / f"reliability_{source}_{view}.png"
            reliability_diagram(
                pairs, out, bins=args.bins,
                title=f"{source} · {view}",
            )
            print(f"wrote {out}")

        # The money shot: synthetic vs CORD side by side, signal-only
        syn_signal = pairs_by.get(("synthetic", "signal"), [])
        cord_signal = pairs_by.get(("cord", "signal"), [])
        if syn_signal and cord_signal:
            out = args.figures / "reliability_signal_synth_vs_cord.png"
            side_by_side_reliability(
                (syn_signal, "synthetic · signal-fired"),
                (cord_signal, "CORD · signal-fired"),
                out, bins=args.bins,
                suptitle="Distribution shift: same signals, different calibration",
            )
            print(f"wrote {out}")

        # Same comparison for the "all" view — end-to-end system behavior
        syn_all = pairs_by.get(("synthetic", "all"), [])
        cord_all = pairs_by.get(("cord", "all"), [])
        if syn_all and cord_all:
            out = args.figures / "reliability_all_synth_vs_cord.png"
            side_by_side_reliability(
                (syn_all, "synthetic · all"),
                (cord_all, "CORD · all"),
                out, bins=args.bins,
                suptitle="End-to-end confidence (including neutral defaults)",
            )
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())