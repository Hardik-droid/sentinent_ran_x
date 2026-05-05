from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DATA_DIR


def normalize_options(options: Any) -> list[str]:
    if options is None:
        return []
    if isinstance(options, dict):
        out = []
        for key in sorted(options.keys()):
            val = options[key]
            label = str(key).strip().upper()
            text = str(val).strip()
            if text.upper().startswith(label):
                out.append(text)
            else:
                out.append(f"{label}. {text}")
        return out
    if isinstance(options, list):
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        out = []
        for i, val in enumerate(options):
            text = str(val).strip()
            if len(text) > 1 and text[0].upper() in labels and text[1:2] in {".", ")", ":"}:
                out.append(text)
            else:
                out.append(f"{labels[i]}. {text}")
        return out
    return [str(options)]


def normalize_item(obj: dict) -> dict | None:
    question = obj.get("question") or obj.get("Question") or obj.get("query") or obj.get("prompt")
    answer = obj.get("answer") or obj.get("Answer") or obj.get("label") or obj.get("correct_answer") or obj.get("correct")
    options = obj.get("options") or obj.get("Options") or obj.get("choices") or obj.get("Choices")

    if options is None:
        # Some TeleQnA variants store options as A/B/C/D fields.
        extracted = {}
        for key in ["A", "B", "C", "D", "E", "a", "b", "c", "d", "e"]:
            if key in obj:
                extracted[key.upper()] = obj[key]
        options = extracted if extracted else []

    if not question or answer is None:
        return None
    return {
        "question": str(question).strip(),
        "options": normalize_options(options),
        "answer": str(answer).strip(),
        "category": str(obj.get("category") or obj.get("Category") or obj.get("topic") or "unknown"),
        "raw": obj,
    }


def load_json_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ["questions", "data", "examples", "items"]:
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    return []


def load_jsonl_records(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_teleqna(path: str | Path | None = None) -> list[dict]:
    root = Path(path) if path else DATA_DIR / "teleqna"
    files = []
    if root.is_file():
        files = [root]
    elif root.exists():
        files = list(root.rglob("*.json")) + list(root.rglob("*.jsonl"))
    data = []
    for fp in files:
        try:
            records = load_jsonl_records(fp) if fp.suffix.lower() == ".jsonl" else load_json_records(fp)
        except Exception as e:
            print(f"[WARN] Could not load TeleQnA file {fp}: {e}")
            continue
        for obj in records:
            if isinstance(obj, dict):
                item = normalize_item(obj)
                if item:
                    data.append(item)
    return data


def sample_benchmark(data: list[dict], n: int = 50) -> list[dict]:
    import random
    return random.sample(data, min(n, len(data)))


def format_mcq(item: dict) -> str:
    options = "\n".join(item.get("options", []))
    return f"{item['question']}\n{options}".strip()


def answer_letter(answer: str) -> str:
    ans = str(answer).strip()
    if not ans:
        return ""
    first = ans[0].upper()
    if first in "ABCDE":
        return first
    return ans.upper()


def correct_option_text(item: dict) -> str:
    ans = answer_letter(item.get("answer", ""))
    options = item.get("options", [])
    if len(ans) == 1 and ans in "ABCDE":
        idx = ord(ans) - ord("A")
        if 0 <= idx < len(options):
            option = options[idx]
            # Remove leading "A." or "A)" so retrieval does not hit on only the label.
            import re
            return re.sub(r"^[A-Ea-e][\.)\:]\s*", "", option).strip()
    return str(item.get("answer", "")).strip()