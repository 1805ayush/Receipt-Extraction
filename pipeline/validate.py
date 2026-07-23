from __future__ import annotations

from typing import Optional

from pydantic import ValidationError

from schema import Receipt

def validate_or_none(raw: dict) -> Optional[Receipt]:
    try:
        return Receipt(**raw)
    except (ValidationError, TypeError, ValueError):
        return None
    
def build_retry_prompt(raw: dict, error: Exception) -> str:
    problems: list[str] = []

    if isinstance(error, ValidationError):
        for e in error.errors():
            loc = ".".join(str(x) for x in e["loc"]) or "(root)"
            msg = e.get("msg", "invalid")
            problems.append(f"- field `{loc}`: {msg}")
    else:
        problems.append(f"- {type(error).__name__}: {error}")

    if not problems:
        problems.append("- output was not valid JSON matching the receipt schema")

    problem_list = "\n".join(problems[:8])  # cap at 8 lines to keep prompt tight

    return (
        "Your previous extraction had the following schema problems:\n"
        f"{problem_list}\n\n"
        "Fix ONLY those fields and return the corrected JSON. "
        "Keep all other fields identical to your previous response. "
        "Return ONLY the JSON object, no prose."
    )