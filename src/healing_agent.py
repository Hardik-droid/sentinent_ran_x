from __future__ import annotations

from .digital_twin import simulate

ROLLBACK_PLANS = {
    "Traffic steering to neighbor cell": "Restore previous handover/load-balancing values",
    "Check PCI/neighbor conflict": "Revert PCI/neighbor changes",
    "Escalate transport inspection": "No RAN parameter change — escalation only",
    "Review handover offset": "Restore previous mobility configuration",
}

ACTION_CANDIDATES = {
    "Congestion": ["Traffic steering to neighbor cell"],
    "RF Interference": ["Check PCI/neighbor conflict"],
    "Backhaul Bottleneck": ["Escalate transport inspection"],
    "Mobility / Load-Balancing Issue": ["Review handover offset"],
}


def heal(diagnosis: str, before_kpi: dict) -> dict:
    candidates = ACTION_CANDIDATES.get(diagnosis, [])
    if not candidates:
        return {"error": "No healing action available for this diagnosis", "sandbox_only": True}

    results = []
    for action in candidates:
        sim = simulate(before_kpi, action)
        improvement = float(before_kpi.get("latency", 0)) - float(sim["after"].get("latency", 0))
        results.append((improvement, action, sim))
    results.sort(reverse=True, key=lambda x: x[0])
    best_improvement, best_action, best_sim = results[0]
    return {
        "selected_action": best_action,
        "expected_latency_improvement_ms": round(best_improvement, 2),
        "risk": best_sim["risk"],
        "rollback": ROLLBACK_PLANS.get(best_action, "Manual review required"),
        "simulation": best_sim,
        "sandbox_only": True,
    }