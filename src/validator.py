from __future__ import annotations

import re

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "was", "were",
    "this", "that", "it", "as", "by", "from", "be", "using", "used", "answer", "source", "sources",
}


def keywords(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9\-]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def check_faithfulness(answer: str, context_chunks: list[dict]) -> dict:
    context_blob = " ".join(c.get("text", "") for c in context_chunks).lower()
    context_keys = keywords(context_blob)
    sentences = [s.strip() for s in re.split(r"[\.\n]+", answer) if s.strip()]
    supported = []
    unsupported = []

    for sentence in sentences:
        sk = keywords(sentence)
        if not sk:
            continue
        overlap = len(sk & context_keys) / max(len(sk), 1)
        if overlap >= 0.30:
            supported.append(sentence)
        else:
            unsupported.append(sentence)

    total = max(len(supported) + len(unsupported), 1)
    score = len(supported) / total
    return {
        "supported": supported,
        "unsupported": unsupported,
        "faithfulness_score": round(score, 4),
        "confidence": "high" if score >= 0.85 else "medium" if score >= 0.60 else "low",
    }