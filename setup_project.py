from pathlib import Path

FOLDERS = [
    "data/teleqna",
    "data/3gpp_rel16",
    "data/3gpp_rel18",
    "data/oran",
    "data/simu5g",
    "data/generic_telecom_docs",
    "vector_db",
    "results",
    "demo_examples",
]

for folder in FOLDERS:
    Path(folder).mkdir(parents=True, exist_ok=True)

examples = {
    "demo_examples/congestion.json": {
        "prb": 93,
        "sinr": 15,
        "latency": 42,
        "throughput_trend": "falling",
        "neighbor_prb": 47,
        "handover_failures": 18,
        "multi_cell": False,
        "neighbor_imbalance": True,
    },
    "demo_examples/interference.json": {
        "prb": 61,
        "sinr": 2,
        "latency": 28,
        "throughput_trend": "falling",
        "neighbor_prb": 58,
        "handover_failures": 25,
        "multi_cell": False,
        "neighbor_imbalance": False,
    },
    "demo_examples/backhaul.json": {
        "prb": 52,
        "sinr": 17,
        "latency": 66,
        "throughput_trend": "falling",
        "neighbor_prb": 55,
        "handover_failures": 4,
        "multi_cell": True,
        "neighbor_imbalance": False,
    },
    "demo_examples/mobility_failure.json": {
        "prb": 78,
        "sinr": 11,
        "latency": 35,
        "throughput_trend": "falling",
        "neighbor_prb": 38,
        "handover_failures": 31,
        "multi_cell": False,
        "neighbor_imbalance": True,
    },
}

import json
for path, payload in examples.items():
    p = Path(path)
    if not p.exists():
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

print("Project folders and demo examples are ready.")