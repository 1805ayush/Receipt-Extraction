from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .content import LOCALES, Locale, generate_receipt_data
from .degrade import degrade

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

WIDTH = 460
MARGIN = 26
LINE_H = 26


@dataclass
class SynthDoc:
    doc_id: str
    image: Image.Image
    ground_truth: dict
    difficulty: int
    locale_code: str


def _font(size: int, bold: bool = False):
    path = FONT_BOLD_PATH if bold else FONT_PATH
    index = FONT_BOLD_INDEX if bold else FONT_INDEX
    if path is None:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(path, size, index=index)
    except OSError:
        if FONT_PATH:
            return ImageFont.truetype(FONT_PATH, size, index=FONT_INDEX)
        return ImageFont.load_default()


def _fmt_money(value: str, decimals: int, symbol: str) -> str:
    from decimal import Decimal
    d = Decimal(value)
    if decimals == 0:
        return f"{symbol}{int(d):,}"
    return f"{symbol}{d:,.2f}"

def render(gt: dict, locale: Locale, rng: random.Random) -> Image.Image:
    decimals = locale.decimals
    symbol = "Rp " if locale.currency == "IDR" else "$"

    n_body = len(gt["items"])
    n_total_lines = sum(
        1 for k in ("subtotal", "tax", "service_charge", "discount") if gt.get(k)
    ) + 1  # + total
    height = MARGIN * 2 + LINE_H * (6 + n_body * 2 + n_total_lines + 4)

    img = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(img)

    f = _font(19)
    fb = _font(20, bold=True)
    fsmall = _font(15)

    y = MARGIN

    def center(text, font, dy=LINE_H):
        nonlocal y
        w = draw.textlength(text, font=font)
        draw.text(((WIDTH - w) / 2, y), text, fill="black", font=font)
        y += dy

    def left(text, font=f, dy=LINE_H):
        nonlocal y
        draw.text((MARGIN, y), text, fill="black", font=font)
        y += dy

    def row(label, value, font=f, dy=LINE_H):
        nonlocal y
        draw.text((MARGIN, y), label, fill="black", font=font)
        vw = draw.textlength(value, font=font)
        draw.text((WIDTH - MARGIN - vw, y), value, fill="black", font=font)
        y += dy

    def rule():
        nonlocal y
        draw.line([(MARGIN, y + 6), (WIDTH - MARGIN, y + 6)], fill="black", width=1)
        y += LINE_H // 2 + 6

    center(gt["store_name"], fb)
    if gt.get("store_address"):
        center(gt["store_address"], fsmall, dy=LINE_H - 4)
    if gt.get("store_phone"):
        center(gt["store_phone"], fsmall, dy=LINE_H - 2)
    center(f"{gt.get('date','')}   {gt.get('time','')}", fsmall)
    rule()

    for it in gt["items"]:
        qty = it["quantity"]
        name = it["name"]
        left(f"{qty} x {name}", f, dy=LINE_H - 2)
        unit_str = (
            _fmt_money(it["unit_price"], decimals, symbol)
            if it.get("unit_price") is not None
            else ""
        )
        line_total = _fmt_money(it["total_price"], decimals, symbol)
        detail = f"  @ {unit_str}" if unit_str else ""
        row(detail, line_total, fsmall, dy=LINE_H)

    rule()

    if gt.get("subtotal"):
        row("Subtotal", _fmt_money(gt["subtotal"], decimals, symbol))
    if gt.get("tax"):
        row("Tax", _fmt_money(gt["tax"], decimals, symbol))
    if gt.get("service_charge"):
        row("Service", _fmt_money(gt["service_charge"], decimals, symbol))
    if gt.get("discount"):
        row("Discount", "-" + _fmt_money(gt["discount"], decimals, symbol))
    rule()
    row("TOTAL", _fmt_money(gt["total"], decimals, symbol), fb)
    y += 6
    left(f"Paid: {gt.get('payment_method','').upper()}", fsmall)
    center("*** THANK YOU ***", fsmall)

    # Crop to actual used height (+ padding).
    return img.crop((0, 0, WIDTH, min(height, y + MARGIN)))

def make_doc(
    seed: int,
    difficulty: int,
    locale_code: str | None = None,
) -> SynthDoc:
    rng = random.Random(seed)
    if locale_code is None:
        locale_code = rng.choice(list(LOCALES.keys()))
    locale = LOCALES[locale_code]

    gen = generate_receipt_data(rng, locale)
    clean = render(gen.data, locale, rng)
    dirty = degrade(clean, rng, difficulty)

    doc_id = f"synth_{locale_code.lower()}_d{difficulty}_{seed:05d}"
    return SynthDoc(
        doc_id=doc_id,
        image=dirty,
        ground_truth=gen.data,
        difficulty=difficulty,
        locale_code=locale_code,
    )

_FONT_CANDIDATES = [
    # macOS — Courier New ships as .ttf (simpler than .ttc)
    ("/System/Library/Fonts/Supplemental/Courier New.ttf", 0,
     "/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 0),
    # macOS — Menlo as .ttc: index 0 = Regular, index 2 = Bold
    ("/System/Library/Fonts/Menlo.ttc", 0,
     "/System/Library/Fonts/Menlo.ttc", 2),
    # Linux (Debian/Ubuntu)
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0,
     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    # Homebrew DejaVu on macOS
    ("/opt/homebrew/share/fonts/DejaVuSansMono.ttf", 0,
     "/opt/homebrew/share/fonts/DejaVuSansMono-Bold.ttf", 0),
]


def _resolve_fonts():
    """Return (regular_path, regular_idx, bold_path, bold_idx) or Nones."""
    from pathlib import Path
    for reg_path, reg_idx, bold_path, bold_idx in _FONT_CANDIDATES:
        if Path(reg_path).exists():
            if not Path(bold_path).exists():
                bold_path, bold_idx = reg_path, reg_idx
            return reg_path, reg_idx, bold_path, bold_idx
    return None, 0, None, 0


FONT_PATH, FONT_INDEX, FONT_BOLD_PATH, FONT_BOLD_INDEX = _resolve_fonts()