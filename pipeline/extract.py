from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from pipeline import vision
from pipeline.validate import validate_or_none, build_retry_prompt
from schema import Receipt

@dataclass
class ExtractionResult:
    """Everything downstream phases need from one document."""

    doc_id: str
    receipt: Optional[Receipt]           
    raw_samples: list[dict] = field(default_factory=list)   
    ocr_text: Optional[str] = None       
    attempts: int = 0                   
    logprobs: Optional[dict] = None      
    error: Optional[str] = None
    backend: str = ""                    
    last_raw_text: Optional[str] = None  

def _first_valid(samples: list[dict]) -> Optional[Receipt]:
    for s in samples:
        r = validate_or_none(s)
        if r is not None:
            return r
    return None

def _retry_extract(image_path: Path, prev_raw: dict, error: Exception) -> tuple[Optional[dict], str]:
    import os
    import re

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    corrective = build_retry_prompt(prev_raw, error)

    prompt = (
        "You previously produced this JSON for a receipt image:\n\n"
        f"{json.dumps(prev_raw, indent=2)}\n\n"
        f"{corrective}"
    )
    parts = [
        prompt,
        types.Part.from_bytes(
            data=image_path.read_bytes(), mime_type="image/png"
        ),
    ]
    resp = client.models.generate_content(
        model=vision.MODEL,
        contents=parts,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=vision.MAX_OUTPUT_TOKENS,
        ),
    )
    text = resp.text or ""
    return vision._parse_json(text), text

def extract(image_path: str | Path,doc_id: str,n_samples: int = 1,max_retries: int = 2) -> ExtractionResult:
    image_path = Path(image_path)

    # 1. N sampled extractions from the vision model.
    try:
        vresp = vision.extract_json(image_path, n_samples=n_samples)
    except Exception as e:
        return ExtractionResult(
            doc_id=doc_id, receipt=None, error=f"vision call failed: {e}",
            backend=vision.MODEL,
        )

    raw_samples = list(vresp.samples)
    last_raw = vresp.raw_texts[-1] if vresp.raw_texts else None

    # 2. First-pass: find any sample that structurally validates.
    receipt = _first_valid(raw_samples)
    attempts = 0

    # 3. If none validated, retry with corrective prompt.
    if receipt is None and raw_samples:
        prev = raw_samples[-1]  # use the last sample as the "previous" one
        for _ in range(max_retries):
            attempts += 1
            try:
                # Re-derive the error by attempting one more time to get a
                # ValidationError to hand to the retry-prompt builder.
                Receipt(**prev)
                # shouldn't reach here (we know it fails), but bail out safely
                break
            except Exception as err:
                fixed, raw_text = _retry_extract(image_path, prev, err)
                last_raw = raw_text
                if fixed is None:
                    continue  # JSON parse failure; try again
                raw_samples.append(fixed)
                fixed_receipt = validate_or_none(fixed)
                if fixed_receipt is not None:
                    receipt = fixed_receipt
                    break
                prev = fixed  # keep iterating on the newest attempt

    err_msg: Optional[str] = None
    if receipt is None:
        err_msg = (
            f"no valid extraction after {n_samples} samples "
            f"+ {attempts} retries (parse_failures={vresp.parse_failures})"
        )

    return ExtractionResult(
        doc_id=doc_id,
        receipt=receipt,
        raw_samples=raw_samples,
        attempts=attempts,
        error=err_msg,
        backend=vision.MODEL,
        last_raw_text=last_raw,
    )