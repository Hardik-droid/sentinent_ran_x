from __future__ import annotations

HEALING_SIMULATIONS = {
    "Traffic steering to neighbor cell": {"delta_prb": -17, "delta_latency": -15, "throughput_trend": "stabilizing", "risk": "Medium"},
    "Check PCI/neighbor conflict": {"delta_prb": 0, "delta_latency": -5, "throughput_trend": "recovering", "risk": "Medium"},
    "Escalate transport inspection": {"delta_prb": 0, "delta_latency": -20, "throughput_trend": "stabilizing", "risk": "High"},
    "Review handover offset": {"delta_prb": -5, "delta_latency": -8, "throughput_trend": "stabilizing", "risk": "Medium"},
}


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def simulate(before_kpi: dict, action: str) -> dict:
    sim = HEALING_SIMULATIONS.get(action, {})
    before_prb = float(before_kpi.get("prb", 0))
    before_latency = float(before_kpi.get("latency", 0))
    after = {
        "prb": round(clamp(before_prb + sim.get("delta_prb", 0), 0, 100), 2),
        "sinr": before_kpi.get("sinr", 0),
        "latency": round(max(0, before_latency + sim.get("delta_latency", 0)), 2),
        "throughput_trend": sim.get("throughput_trend", before_kpi.get("throughput_trend", "unknown")),
    }
    return {"before": before_kpi, "action": action, "after": after, "risk": sim.get("risk", "Unknown")}