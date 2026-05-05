from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from .config import VECTOR_DB_DIR, COLLECTION_NAME, EMBED_MODEL


def safe_metadata(meta: dict) -> dict:
    clean = {}
    for key, value in meta.items():
        if key == "text":
            continue
        if value is None:
            clean[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


class TelecomVectorStore:
    def __init__(self, db_path: Path = VECTOR_DB_DIR, collection_name: str = COLLECTION_NAME):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(db_path))
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        self.embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if self._cuda_available() else "cpu")

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_chunks(self, chunks: list[dict], batch_size: int = 64) -> None:
        if not chunks:
            return
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            ids = [str(c["id"]) for c in batch]
            texts = [c["text"] for c in batch]
            metadatas = [safe_metadata(c) for c in batch]
            embeddings = self.embedder.encode(
                texts,
                batch_size=min(batch_size, 32),
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()
            self.collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if self.count() == 0:
            return []
        emb = self.embedder.encode([query], normalize_embeddings=True).tolist()[0]
        res = self.collection.query(query_embeddings=[emb], n_results=min(top_k, self.count()))
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]
        out = []
        for i, text in enumerate(docs):
            out.append({
                "id": ids[i] if i < len(ids) else f"vector_{i}",
                "text": text,
                "metadata": metas[i] if i < len(metas) else {},
                "score": 1.0 - float(distances[i]) if i < len(distances) else 0.0,
                "retrieval_type": "vector",
            })
        return out

    def count(self) -> int:
        return int(self.collection.count())

    def get_all(self) -> list[dict]:
        if self.count() == 0:
            return []
        res = self.collection.get(include=["documents", "metadatas"])
        out = []
        for i, text in enumerate(res.get("documents", [])):
            out.append({
                "id": res.get("ids", [])[i],
                "text": text,
                "metadata": res.get("metadatas", [])[i],
            })
        return out