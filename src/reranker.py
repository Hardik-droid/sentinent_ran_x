from __future__ import annotations

from sentence_transformers import CrossEncoder

from .config import RERANK_MODEL, TOP_K_RERANK


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(RERANK_MODEL, device="cuda" if self._cuda_available() else "cpu")

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def rerank(self, query: str, candidates: list[dict], top_k: int = TOP_K_RERANK) -> list[dict]:
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        ranked = []
        for score, cand in zip(scores, candidates):
            item = dict(cand)
            item["rerank_score"] = float(score)
            ranked.append(item)
        ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]