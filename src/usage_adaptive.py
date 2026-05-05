from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import time

from .config import DEFAULT_TELE_LLM, OPTIONAL_TELE_LLM_3B, ENABLE_3B_MODEL, RESULTS_DIR


@dataclass
class AdaptiveEvent:
    query_type: str
    selected_model: str
    retrieval_boosts: list[str]
    fasting_mode: bool


class UsageAdaptiveLayer:
    """
    Usage-Adaptive Intelligence Layer.

    RTX 4050 policy:
    - Default and recommended generation model is always 1B Tele-LLM.
    - 3B model is optional and disabled unless ENABLE_3B_MODEL=True.
    - Query profiling still boosts retrieval clusters.
    - Fasting mode logs idle heavy-module state.
    """

    def __init__(self, fasting_threshold_seconds: int = 300):
        self.query_type_counts: Counter[str] = Counter()
        self.keyword_counts: Counter[str] = Counter()
        self.model_history: list[dict] = []
        self.fasting_events: list[dict] = []
        self.last_heavy_query_time = time.time()
        self.fasting_threshold = fasting_threshold_seconds
        self.fasting_mode = False

    def log_query(self, query: str, query_type: str) -> None:
        self.query_type_counts[query_type] += 1
        lowered = query.lower()
        for key in ["congestion", "handover", "interference", "backhaul", "ric", "oran", "3gpp", "prb", "sinr"]:
            if key in lowered:
                self.keyword_counts[key] += 1
        if query_type in {"rca", "healing"}:
            self.last_heavy_query_time = time.time()
            self.fasting_mode = False

    def select_model(self, query_type: str) -> str:
        if ENABLE_3B_MODEL and query_type in {"rca", "healing"}:
            return OPTIONAL_TELE_LLM_3B
        return DEFAULT_TELE_LLM

    def retrieval_boosts(self) -> list[str]:
        if not self.keyword_counts:
            return []
        return [kw for kw, _ in self.keyword_counts.most_common(3)]

    def check_fasting(self) -> bool:
        idle_time = time.time() - self.last_heavy_query_time
        if idle_time > self.fasting_threshold and not self.fasting_mode:
            self.fasting_mode = True
            self.fasting_events.append({"timestamp": time.time(), "idle_seconds": round(idle_time, 2)})
        return self.fasting_mode

    def dominant_query_type(self) -> str:
        if not self.query_type_counts:
            return "qa"
        return self.query_type_counts.most_common(1)[0][0]

    def record_event(self, query: str, query_type: str) -> AdaptiveEvent:
        self.log_query(query, query_type)
        self.check_fasting()
        model = self.select_model(query_type)
        boosts = self.retrieval_boosts()
        event = AdaptiveEvent(query_type, model, boosts, self.fasting_mode)
        self.model_history.append({
            "timestamp": time.time(),
            "query_type": query_type,
            "selected_model": model,
            "retrieval_boosts": boosts,
            "fasting_mode": self.fasting_mode,
        })
        self.save_log()
        return event

    def get_log(self) -> dict:
        return {
            "query_distribution": dict(self.query_type_counts),
            "keyword_distribution": dict(self.keyword_counts),
            "dominant_type": self.dominant_query_type(),
            "fasting_mode": self.fasting_mode,
            "recommended_model": DEFAULT_TELE_LLM,
            "model_history": self.model_history[-20:],
            "fasting_events": self.fasting_events[-20:],
        }

    def save_log(self) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "adaptation_log.json").write_text(json.dumps(self.get_log(), indent=2), encoding="utf-8")