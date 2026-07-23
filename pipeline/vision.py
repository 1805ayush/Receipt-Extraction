from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

MODEL = "gemini-3.1-flash-lite"
TEMPERATURE_SAMPLING = 0.4  
MAX_OUTPUT_TOKENS = 2048

_PROMPT = """\
Extract the receipt into JSON matching this schema exactly. Return ONLY the
JSON object, no prose, no code fences.

Required fields:
  store_name  (string)
  total       (string, the final amount paid, no currency symbol)

Optional fields (include if visible, omit if not):
  store_address, store_phone  (strings)
  date        (YYYY-MM-DD)
  time        (HH:MM, 24-hour)
  currency    (ISO-like: USD, IDR, ...)
  items       (array of {name, quantity, unit_price, total_price})
  subtotal, tax, service_charge, discount  (strings, no currency symbol)
  payment_method  (one of: cash, card, mobile, voucher, other, unknown)

Rules:
  - Money as plain digits: "12.50" or "75000". No "$", no "Rp", no thousand
    separators.
  - If a field is not visible or you cannot read it confidently, OMIT it.
    Do not guess. Missing is honest; wrong is expensive.
  - Return valid JSON. No comments, no trailing commas.
"""

@dataclass
class VisionResponse:
    samples: list[dict]
    raw_texts: list[str]
    parse_failures: int
    model: str = MODEL

def _client()-> genai.Client:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set in environment")
    return genai.Client(api_key=key)

def _parse_json(text:str)-> Optional[dict]:
    text = text.strip()

    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    
def extract_json(image_path: str | Path, n_samples: int = 1) -> VisionResponse:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    
    client = _client()
    img_bytes = image_path.read_bytes()
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"

    parts = [
        _PROMPT,
        types.Part.from_bytes(data=img_bytes, mime_type=mime),
    ]

    temperature = 0.0 if n_samples == 1 else TEMPERATURE_SAMPLING
    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    samples: list[dict] = []
    raw_texts: list[str] = []
    parse_failures = 0

    for _ in range(n_samples):
        resp = client.models.generate_content(
            model=MODEL, contents=parts, config=config
        )
        text = resp.text or ""
        raw_texts.append(text)
        parsed = _parse_json(text)
        if parsed is None:
            parse_failures += 1
        else:
            samples.append(parsed)

    return VisionResponse(
        samples=samples,
        raw_texts=raw_texts,
        parse_failures=parse_failures,
        model=MODEL,
    )