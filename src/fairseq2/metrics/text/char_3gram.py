from __future__ import annotations

from collections import Counter

import regex


def _normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = regex.sub(r"\b(a|an|the)\b", " ", text)
    text = regex.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def calculate_3gram_recall_score(prediction: str, reference: str) -> float:
    """Character-level 3-gram recall within word boundaries.

    For each whitespace-separated word, extracts character 3-grams (or the whole
    word if shorter than 3 chars). Recall is computed against the reference's
    n-gram bag. Note: this is *not* ROUGE-3 (which uses word n-grams).
    """
    def get_ngrams(s: str, n: int = 3) -> list[str]:
        tokens: list[str] = []
        for w in s.split():
            l = len(w)
            if l < n:
                tokens.append(w)
            else:
                for i in range(l - n + 1):
                    tokens.append(w[i : i + n])
        return tokens

    ref_tokens = get_ngrams(_normalize(reference))
    if not ref_tokens:
        return 0.0
    pred_tokens = get_ngrams(_normalize(prediction))
    common = Counter(pred_tokens) & Counter(ref_tokens)
    return sum(common.values()) / len(ref_tokens)
