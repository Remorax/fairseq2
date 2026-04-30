from __future__ import annotations

import regex


def _normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = regex.sub(r"\b(a|an|the)\b", " ", text)
    text = regex.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def calculate_em_score(prediction: str, reference: str) -> float:
    """Exact-match score after lowercasing, article stripping, and punctuation removal."""
    return 1.0 if _normalize(prediction) == _normalize(reference) else 0.0
