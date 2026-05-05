from __future__ import annotations

import re

CHUNK_SIZE = 1400
CHUNK_OVERLAP = 220


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        cut = text.rfind("\n", start, end)
        if cut == -1 or cut <= start + chunk_size // 2:
            cut = end
        chunk = text[start:cut].strip()
        if chunk:
            chunks.append(chunk)
        if cut >= len(text):
            break
        start = max(0, cut - overlap)
    return chunks


def topic_from_text(text: str) -> str:
    t = text.lower()
    topics = []
    for key in ["handover", "near-rt ric", "non-rt ric", "o-ran", "prb", "sinr", "latency", "backhaul", "congestion", "mobility", "interference", "3gpp"]:
        if key in t:
            topics.append(key)
    return ", ".join(topics[:5])


def chunk_document(doc: dict) -> list[dict]:
    chunks = split_text(doc["text"])
    out = []
    for i, chunk in enumerate(chunks):
        out.append({
            "id": f"{doc.get('filename', 'doc')}_{i}",
            "text": chunk,
            "source_type": doc.get("source_type", "unknown"),
            "source": doc.get("source", "unknown"),
            "filename": doc.get("filename", "unknown"),
            "path": doc.get("path", ""),
            "release": doc.get("release", ""),
            "section": doc.get("section", ""),
            "topic": topic_from_text(chunk),
            "chunk_index": i,
        })
    return out


def chunk_all(documents: list[dict]) -> list[dict]:
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc))
    # Ensure unique IDs even when duplicate filenames exist.
    seen = {}
    for chunk in all_chunks:
        base = chunk["id"]
        count = seen.get(base, 0)
        seen[base] = count + 1
        if count:
            chunk["id"] = f"{base}_{count}"
    return all_chunks