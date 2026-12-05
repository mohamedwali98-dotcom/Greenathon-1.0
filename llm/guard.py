"""Number guard: every number in LLM text must come from the computed statistics."""
from __future__ import annotations

import re

# A number not glued to letters, digits, '_' or '.' on either side (so "Z12", "F2", "qwen3" are ignored).
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w]|\.\d)")
ALWAYS_ALLOWED = {14.0, 15.0}  # SDG 14 and SDG 15


def _matches(token: str, allowed: set[float]) -> bool:
    x = float(token)
    decimals = len(token.split(".")[1]) if "." in token else 0
    for v in allowed | ALWAYS_ALLOWED:
        for cand in (v, -v):
            if decimals == 0:
                if abs(cand - round(cand)) < 1e-9 and abs(cand - x) < 1e-9:
                    return True
            elif abs(round(cand, decimals) - x) < 1e-9:
                return True
    return False


def check(text: str, allowed: set[float]) -> list[str]:
    """Return the number tokens in `text` that match no allowed value at the precision written."""
    return [m.group() for m in _NUM.finditer(text) if not _matches(m.group(), allowed)]
