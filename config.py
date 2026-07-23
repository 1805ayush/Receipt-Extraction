from __future__ import annotations

from pathlib import Path
import os


_DEPLOY_MODE = os.environ.get("DEPLOY") == "1"
ROOT = Path(__file__).resolve().parent

if _DEPLOY_MODE:
    DATA_DIR = ROOT / "data_deploy" / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    SYNTHETIC_IMAGES = SYNTHETIC_DIR / "images"
    SYNTHETIC_GT = SYNTHETIC_DIR / "ground_truth"
    REAL_DIR = DATA_DIR / "real"
    REAL_IMAGES = REAL_DIR / "images"
    REAL_GT = REAL_DIR / "ground_truth"
    SYNTHETIC_MANIFEST = ROOT / "data_deploy" / "manifest.jsonl"
else:
    DATA_DIR = ROOT / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    SYNTHETIC_IMAGES = SYNTHETIC_DIR / "images"
    SYNTHETIC_GT = SYNTHETIC_DIR / "ground_truth"
    REAL_DIR = DATA_DIR / "real"
    REAL_IMAGES = REAL_DIR / "images"
    REAL_GT = REAL_DIR / "ground_truth"
    SYNTHETIC_MANIFEST = SYNTHETIC_DIR / "manifest.jsonl"


_ALL_DIRS = [
    DATA_DIR,
    SYNTHETIC_DIR,
    SYNTHETIC_IMAGES,
    SYNTHETIC_GT,
    REAL_DIR,
    REAL_IMAGES,
    REAL_GT,
]

def ensure_dirs() -> None:
    for d in _ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)

ensure_dirs()