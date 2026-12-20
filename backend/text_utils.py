"""Text normalization and similarity helpers for correction validation."""
from __future__ import annotations

import re
from typing import Set


def normalize_text(text: str) -> str:
    lowered = (text or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", lowered).strip()


def token_set(text: str) -> Set[str]:
    norm = normalize_text(text)
    return {t for t in norm.split() if t}


def token_jaccard(a: str, b: str) -> float:
    sa, sb = token_set(a), token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0
