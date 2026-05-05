from __future__ import annotations

RCA_PATTERNS = [
    {
        "name": "Congestion",
        "conditions": lambda kpi: kpi.get("prb", 0) > 85 and kpi.get("sinr", 20) > 10 and kpi.get("latency", 0) > 30,
        "evidence": ["PRB utilization is high", "SINR is still acceptable", "Latency is elevated"],
        "rejected": "RF interference is less likely because SINR did not collapse first.",
    },
    {
        "name": "RF Interference",
        "conditions": lambda kpi: kpi.get("sinr", 20) < 5 and kpi.get("throughput_trend", "") == "falling",
        "evidence": ["SINR is critically degraded", "Throughput trend is falling"],
        "rejected": "Pure congestion is less likely unless PRB saturation is also present.",
    },
    {
        "name": "Backhaul Bottleneck",
        "conditions": lambda kpi: kpi.get("latency", 0) > 40 and kpi.get("prb", 100) < 70 and bool(kpi.get("multi_cell", False)),
        "evidence": ["Latency is high across multiple cells", "PRB is not saturated"],
        "rejected": "Single-cell congestion is less likely because PRB is normal.",
    },
    {
        "name": "Mobility / Load-Balancing Issue",
        "conditions": lambda kpi: kpi.get("handover_failures", 0) > 10 and bool(kpi.get("neighbor_imbalance", False)),
        "evidence": ["Handover failures are high", "Neighbor PRB imbalance exists"],
        "rejected": "Backhaul-only issue is less likely because neighbor imbalance is visible.",
    },
]


def run_rca(kpi_snapshot: dict) -> dict:
    for pattern in RCA_PATTERNS:
        if pattern["conditions"](kpi_snapshot):
            return {
                "diagnosis": pattern["name"],
                "evidence": pattern["evidence"],
                "rejected_alternative": pattern["rejected"],
                "confidence": "High" if pattern["name"] in {"Congestion", "RF Interference"} else "Medium",
            }
    return {
        "diagnosis": "Unknown",
        "evidence": ["No strong KPI pattern matched"],
        "rejected_alternative": "N/A",
        "confidence": "Low",
    }