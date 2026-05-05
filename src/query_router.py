MODES = ["qa", "benchmark", "rca", "healing"]

KEYWORDS_RCA = ["prb", "sinr", "latency", "throughput", "handover", "kpi", "%", "rsrp", "rsrq"]
KEYWORDS_HEALING = ["heal", "fix", "recommend", "action", "sandbox", "rollback", "optimize"]
KEYWORDS_BENCHMARK = ["option a", "option b", "which of the following", "teleqna", "multiple choice"]


def route_query(query: str) -> str:
    q = (query or "").lower()
    if any(k in q for k in KEYWORDS_BENCHMARK):
        return "benchmark"
    if any(k in q for k in KEYWORDS_HEALING):
        return "healing"
    if any(k in q for k in KEYWORDS_RCA):
        return "rca"
    return "qa"