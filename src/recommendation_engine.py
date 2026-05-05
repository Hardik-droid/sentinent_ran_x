RECOMMENDATIONS = {
    "Congestion": {
        "action": "Traffic steering to neighbor cell",
        "risk": "Low-Medium",
        "rollback": "Restore previous handover/load-balancing values",
        "evidence_link": "PRB utilization threshold exceeded while SINR stayed normal",
    },
    "RF Interference": {
        "action": "Check PCI/neighbor conflict",
        "risk": "Medium",
        "rollback": "Revert PCI/neighbor changes",
        "evidence_link": "SINR degradation precedes throughput drop",
    },
    "Backhaul Bottleneck": {
        "action": "Escalate transport inspection",
        "risk": "High",
        "rollback": "No RAN parameter change; escalation-only action",
        "evidence_link": "Multi-cell latency spike with normal PRB",
    },
    "Mobility / Load-Balancing Issue": {
        "action": "Review handover offset",
        "risk": "Medium",
        "rollback": "Restore previous mobility configuration",
        "evidence_link": "Handover failure rate and neighbor imbalance",
    },
}


def recommend(diagnosis: str) -> dict:
    return RECOMMENDATIONS.get(
        diagnosis,
        {
            "action": "Manual investigation",
            "risk": "Unknown",
            "rollback": "N/A",
            "evidence_link": "No pattern matched",
        },
    )