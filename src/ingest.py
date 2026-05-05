from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pypdf import PdfReader

from .config import SOURCE_FOLDERS


def infer_source_type(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if "teleqna" in parts:
        return "TeleQnA"
    if "3gpp_rel16" in parts:
        return "3GPP Release 16"
    if "3gpp_rel18" in parts:
        return "3GPP Release 18"
    if "oran" in parts:
        return "O-RAN"
    if "simu5g" in parts:
        return "Simu5G"
    return "Generic Telecom"


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(txt)
    return "\n".join(pages)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_csv(path: Path, max_rows: int = 200) -> str:
    df = pd.read_csv(path, nrows=max_rows)
    rows = []
    for _, row in df.iterrows():
        parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
        rows.append(" | ".join(parts))
    return "\n".join(rows)


def flatten_json_record(record: Any) -> str:
    if isinstance(record, dict):
        return " | ".join(f"{k}: {v}" for k, v in record.items() if not isinstance(v, (dict, list)))
    return str(record)


def read_json(path: Path, max_records: int = 500) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    data = json.loads(raw)
    if isinstance(data, list):
        return "\n".join(flatten_json_record(x) for x in data[:max_records])
    if isinstance(data, dict):
        if "questions" in data and isinstance(data["questions"], list):
            return "\n".join(flatten_json_record(x) for x in data["questions"][:max_records])
        return flatten_json_record(data)
    return str(data)


def read_jsonl(path: Path, max_records: int = 500) -> str:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(flatten_json_record(json.loads(line)))
            except json.JSONDecodeError:
                rows.append(line)
    return "\n".join(rows)


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in {".txt", ".md"}:
        return read_text(path)
    if suffix == ".csv":
        return read_csv(path)
    if suffix == ".json":
        return read_json(path)
    if suffix == ".jsonl":
        return read_jsonl(path)
    return ""


def ingest_folder(folder_path: Path) -> list[dict]:
    documents = []
    if not folder_path.exists():
        return documents
    for path in folder_path.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".pdf", ".txt", ".md", ".csv", ".json", ".jsonl"}:
            continue
        try:
            text = read_file(path)
        except Exception as e:
            print(f"[WARN] Could not read {path}: {e}")
            continue
        if not text.strip():
            continue
        documents.append({
            "source_type": infer_source_type(path),
            "source": str(folder_path),
            "filename": path.name,
            "path": str(path),
            "text": text,
        })
    return documents


def ingest_all() -> list[dict]:
    all_docs = []
    for folder in SOURCE_FOLDERS:
        all_docs.extend(ingest_folder(folder))
    return all_docs