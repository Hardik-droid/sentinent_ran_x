from __future__ import annotations

import json
import re
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

from .config import RESULTS_DIR, TOP_K_RETRIEVAL, TOP_K_RERANK, TARGET_KPIS
from .generator import build_mcq_prompt
from .teleqna_loader import load_teleqna, format_mcq, correct_option_text, answer_letter
from .validator import check_faithfulness


def normalize_answer(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", str(x).strip().upper())


def extract_predicted_answer(answer: str) -> str:
    text = str(answer).strip()
    patterns = [
        r"(?i)answer\s*[:\-]\s*([A-E])\b",
        r"(?i)^\s*([A-E])\b",
        r"\b([A-E])\s*[\.)]",
    ]
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            return m.group(1).upper()
    return ""


def retrieval_hit_rank(gold_text: str, retrieved: List[Dict]) -> int | None:
    """
    Uses full correct answer text, not single-letter A/B/C/D labels.
    This avoids fake hits where letter 'a' appears in every English sentence.
    """
    gold = str(gold_text).strip().lower()
    if not gold:
        return None
    if len(gold) == 1 and gold.isalpha():
        # Only count option-marker labels, never raw substring letters.
        pattern = re.compile(rf"\b{re.escape(gold)}[\.)\:]", re.IGNORECASE)
        for rank, chunk in enumerate(retrieved, 1):
            if pattern.search(chunk.get("text", "")):
                return rank
        return None

    gold_tokens = set(re.findall(r"[a-zA-Z0-9\-]{3,}", gold))
    for rank, chunk in enumerate(retrieved, 1):
        text = chunk.get("text", "").lower()
        if gold in text:
            return rank
        text_tokens = set(re.findall(r"[a-zA-Z0-9\-]{3,}", text))
        if gold_tokens and len(gold_tokens & text_tokens) / len(gold_tokens) >= 0.55:
            return rank
    return None


def compute_metrics(rows: List[Dict]) -> Dict:
    n = max(len(rows), 1)
    rr_sum = 0.0
    topk_hits = 0
    recall_hits = 0
    correct = 0
    faithfulness_scores = []

    for r in rows:
        rank = r.get("hit_rank")
        if rank:
            rr_sum += 1.0 / rank
        if r.get("top_k_hit"):
            topk_hits += 1
        if r.get("recall_hit"):
            recall_hits += 1
        if normalize_answer(r.get("gold_answer", "")) == normalize_answer(r.get("predicted_answer", "")):
            correct += 1
        faithfulness_scores.append(float(r.get("faithfulness", 0)))

    return {
        "MRR": round(rr_sum / n, 4),
        "Top-k Accuracy": round(topk_hits / n, 4),
        "Recall": round(recall_hits / n, 4),
        "Accuracy": round(correct / n, 4),
        "Faithfulness": round(sum(faithfulness_scores) / max(len(faithfulness_scores), 1), 4),
    }


def run_teleqna_eval(hybrid_retriever, reranker, llm_manager, adaptive_layer, limit: int = 20) -> Dict:
    data = load_teleqna()[:limit]
    rows = []
    for item in tqdm(data, desc="TeleQnA evaluation"):
        question_text = format_mcq(item)
        event = adaptive_layer.record_event(question_text, "benchmark")

        candidates = hybrid_retriever.search(
            question_text,
            top_k=TOP_K_RETRIEVAL,
            retrieval_boosts=event.retrieval_boosts,
        )
        reranked = reranker.rerank(question_text, candidates, top_k=TOP_K_RERANK)

        prompt = build_mcq_prompt(item["question"], item.get("options", []), reranked)
        answer = llm_manager.generate(prompt, model_name=event.selected_model)
        validation = check_faithfulness(answer, reranked)
        pred = extract_predicted_answer(answer)
        gold_letter = answer_letter(item["answer"])
        gold_text = correct_option_text(item)

        top_k_hit = retrieval_hit_rank(gold_text, reranked) is not None
        recall_hit = retrieval_hit_rank(gold_text, candidates) is not None
        rank = retrieval_hit_rank(gold_text, reranked)

        rows.append({
            "question": item["question"],
            "gold_answer": gold_letter,
            "gold_text": gold_text,
            "predicted_answer": pred,
            "raw_output": answer,
            "hit_rank": rank,
            "top_k_hit": top_k_hit,
            "recall_hit": recall_hit,
            "faithfulness": validation["faithfulness_score"],
        })

    metrics = compute_metrics(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "teleqna_eval.csv", index=False)
    (RESULTS_DIR / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"metrics": metrics, "rows": rows, "targets": TARGET_KPIS}