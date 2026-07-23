"""One-shot: build a compressed `data_deploy/` slice for the deployed demo.

Reads originals from data/. Writes downsized+recompressed copies to
data_deploy/. Preserves ground_truth JSON as-is (tiny). Rewrites the
manifest.jsonl so image paths point at data_deploy/.

    python -m scripts.prepare_deploy
    python -m scripts.prepare_deploy --max-width 1000 --jpeg-quality 70

Targets ~30 MB total across ~289 images. Original files are untouched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

import config


DEPLOY_ROOT = config.ROOT / "data_deploy"


def _resize(im: Image.Image, max_width: int) -> Image.Image:
    if im.width <= max_width:
        return im
    ratio = max_width / im.width
    new_h = int(im.height * ratio)
    return im.resize((max_width, new_h), Image.LANCZOS)


def _process_image(src: Path, dst: Path, max_width: int, jpeg_quality: int) -> tuple[int, int]:
    """Return (src_bytes, dst_bytes)."""
    src_bytes = src.stat().st_size
    im = Image.open(src).convert("RGB")
    im = _resize(im, max_width)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # JPEG is dramatically smaller than PNG for photographs. Receipts have
    # some text detail but JPEG at q=75 is visually indistinguishable for
    # our UI display size (~500 px wide).
    im.save(dst, "JPEG", quality=jpeg_quality, optimize=True)
    return src_bytes, dst.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-width", type=int, default=1000,
                    help="downscale images wider than this")
    ap.add_argument("--jpeg-quality", type=int, default=75,
                    help="JPEG quality 1-95 (75 is a good default)")
    ap.add_argument("--fresh", action="store_true",
                    help="wipe data_deploy/ first")
    args = ap.parse_args()

    if args.fresh and DEPLOY_ROOT.exists():
        shutil.rmtree(DEPLOY_ROOT)
    DEPLOY_ROOT.mkdir(parents=True, exist_ok=True)

    total_src = total_dst = n_images = 0

    # ---- rewrite manifest, copying/converting each doc's image ----
    manifest_out = DEPLOY_ROOT / "manifest.jsonl"
    rows_out = []
    with config.SYNTHETIC_MANIFEST.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            old_img = config.ROOT / row["image_path"]
            if not old_img.exists():
                print(f"skip missing: {old_img}", file=sys.stderr)
                continue

            # Rename .png -> .jpg in deploy tree; keep original dir shape
            rel = Path(row["image_path"]).with_suffix(".jpg")
            new_img = DEPLOY_ROOT / rel
            src_b, dst_b = _process_image(old_img, new_img, args.max_width, args.jpeg_quality)
            total_src += src_b
            total_dst += dst_b
            n_images += 1

            # Ground truth: copy JSON verbatim (they're tiny)
            old_gt = config.ROOT / row["ground_truth_path"]
            new_gt = DEPLOY_ROOT / row["ground_truth_path"]
            new_gt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_gt, new_gt)

            row["image_path"] = f"data_deploy/{rel}"
            row["ground_truth_path"] = f"data_deploy/{row['ground_truth_path']}"
            rows_out.append(row)

            if n_images % 50 == 0:
                print(f"  processed {n_images}...")

    with manifest_out.open("w") as fh:
        for row in rows_out:
            fh.write(json.dumps(row) + "\n")

    print(f"\nprocessed {n_images} images")
    print(f"  original total: {total_src / 1024**2:.1f} MB")
    print(f"  deploy total:   {total_dst / 1024**2:.1f} MB")
    print(f"  reduction:      {total_src / total_dst:.1f}x")
    print(f"  manifest:       {manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
