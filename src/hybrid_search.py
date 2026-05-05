from __future__ import annotations

import re
from rank_bm25 import BM25Okapi

from .config import TOP_K_RETRIEVAL
from .retriever import TelecomVectorStore


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\-]+", text.lower())


class HybridRetriever:
    def __init__(self, vector_store: TelecomVectorStore):
        self.vector_store = vector_store
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        self.docs = self.vector_store.get_all()
        self.corpus = [d["text"] for d in self.docs]
        tokenized = [tokenize(doc) for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        if not self.bm25 or not self.docs:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        out = []
        for i in ranked_idx:
            item = dict(self.docs[i])
            item["score"] = float(scores[i])
            item["retrieval_type"] = "bm25"
            out.append(item)
        return out

    def boost_score(self, item: dict, boosts: list[str]) -> float:
        if not boosts:
            return 0.0
        haystack = (item.get("text", "") + " " + " ".join(str(v) for v in item.get("metadata", {}).values())).lower()
        return sum(0.08 for b in boosts if b.lower() in haystack)

    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL, retrieval_boosts: list[str] | None = None) -> list[dict]:
        retrieval_boosts = retrieval_boosts or []
        vector = self.vector_store.search(query, top_k=top_k)
        bm25 = self.bm25_search(query, top_k=top_k)

        merged = {}
        for item in vector + bm25:
            key = item.get("id") or item.get("text", "")[:160]
            if key not in merged:
                merged[key] = item
            else:
                merged[key]["score"] = max(float(merged[key].get("score", 0)), float(item.get("score", 0)))
                merged[key]["retrieval_type"] += "+" + item.get("retrieval_type", "")

        results = list(merged.values())
        for item in results:
            item["score"] = float(item.get("score", 0)) + self.boost_score(item, retrieval_boosts)
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results[:top_k]