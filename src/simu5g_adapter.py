"""
Convert raw OMNeT++ / Simu5G scavetool CSV output into the simplified
SENTIENT RAN X RCA schema.

Input:
    data/simu5g/raw_results/simu5g_raw.csv

Outputs:
    data/simu5g/metric_catalog.csv
    data/simu5g/simu5g_failure_scenarios.csv

Important:
The raw Simu5G Standalone run is mostly a normal scenario. For RCA demo,
this script creates controlled failure variants seeded from the Simu5G
baseline. Do not claim these are real operator failures.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_RAW = Path("data/simu5g/raw_results/simu5g_raw.csv")
DEFAULT_OUT = Path("data/simu5g/simu5g_failure_scenarios.csv")
DEFAULT_CATALOG = Path("data/simu5g/metric_catalog.csv")


def _safe_float_list(value: object) -> list[float]:
    if pd.isna(value):
        return []

    text = str(value).strip()
    if not text:
        return []

    values: list[float] = []
    for part in text.split():
        try:
            values.append(float(part))
        except ValueError:
            continue
    return values


def _name_match(text: str, keywords: Iterable[str]) -> bool:
    text = str(text).lower()
    return any(keyword.lower() in text for keyword in keywords)


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw Simu5G CSV not found: {path}")

    df = pd.read_csv(path)
    required = {"run", "type", "module", "name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw Simu5G CSV missing expected columns: {missing}")
    return df


def create_metric_catalog(raw: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    cols = ["type", "module", "name"]
    available = [col for col in cols if col in raw.columns]

    catalog = (
        raw[available]
        .fillna("")
        .astype(str)
        .drop_duplicates()
        .sort_values(available)
        .reset_index(drop=True)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out_path, index=False)
    return catalog


def extract_vector_values(raw: pd.DataFrame, keywords: Iterable[str]) -> list[float]:
    if "vecvalue" not in raw.columns:
        return []

    mask = raw["name"].fillna("").astype(str).apply(lambda name: _name_match(name, keywords))
    selected = raw[mask]

    values: list[float] = []
    for _, row in selected.iterrows():
        values.extend(_safe_float_list(row.get("vecvalue")))
    return values


def extract_scalar_values(raw: pd.DataFrame, keywords: Iterable[str]) -> list[float]:
    if "value" not in raw.columns:
        return []

    mask = raw["name"].fillna("").astype(str).apply(lambda name: _name_match(name, keywords))
    selected = raw[mask]

    values: list[float] = []
    for _, row in selected.iterrows():
        try:
            if pd.notna(row.get("value")):
                values.append(float(row.get("value")))
        except ValueError:
            continue
    return values


def estimate_metric(raw: pd.DataFrame, vector_keywords: list[str], scalar_keywords: list[str], fallback: float) -> float:
    vector_values = extract_vector_values(raw, vector_keywords)
    if vector_values:
        clean = [value for value in vector_values if np.isfinite(value)]
        if clean:
            return float(np.mean(clean[-min(20, len(clean)) :]))

    scalar_values = extract_scalar_values(raw, scalar_keywords)
    if scalar_values:
        clean = [value for value in scalar_values if np.isfinite(value)]
        if clean:
            return float(np.mean(clean))

    return fallback


def infer_trend(values: list[float]) -> str:
    clean = [value for value in values if np.isfinite(value)]
    if len(clean) < 2:
        return "stable"

    window = max(1, len(clean) // 4)
    first = float(np.mean(clean[:window]))
    last = float(np.mean(clean[-window:]))

    if last < first * 0.90:
        return "falling"
    if last > first * 1.10:
        return "rising"
    return "stable"


def build_sentient_rows(raw: pd.DataFrame) -> pd.DataFrame:
    throughput_keywords = ["throughput", "packetReceived", "packet received", "rcvd", "rx", "bytes", "packet"]
    latency_keywords = ["delay", "latency", "endToEndDelay", "packetDelay"]

    throughput_values = extract_vector_values(raw, throughput_keywords)
    baseline_throughput = estimate_metric(raw, throughput_keywords, throughput_keywords, fallback=100.0)
    baseline_latency = estimate_metric(raw, latency_keywords, latency_keywords, fallback=12.0)

    if baseline_latency < 1.0:
        baseline_latency *= 1000.0

    baseline_trend = infer_trend(throughput_values)
    rows = [
        {
            "timestamp": 0,
            "cell_id": "Simu5G_Cell_A",
            "scenario": "normal_simu5g_standalone",
            "prb": 52.0,
            "sinr": 18.0,
            "latency": round(float(baseline_latency), 3),
            "throughput": round(float(baseline_throughput), 3),
            "throughput_trend": baseline_trend,
            "handover_failures": 1,
            "neighbor_prb": 49.0,
            "multi_cell": False,
            "data_origin": "real_simu5g_export",
        },
        {
            "timestamp": 1,
            "cell_id": "Simu5G_Cell_B",
            "scenario": "congestion_controlled_variant",
            "prb": 94.0,
            "sinr": 15.0,
            "latency": round(max(42.0, baseline_latency * 2.5), 3),
            "throughput": round(max(1.0, baseline_throughput * 0.55), 3),
            "throughput_trend": "falling",
            "handover_failures": 14,
            "neighbor_prb": 47.0,
            "multi_cell": False,
            "data_origin": "simu5g_seeded_controlled_failure",
        },
        {
            "timestamp": 2,
            "cell_id": "Simu5G_Cell_C",
            "scenario": "rf_interference_controlled_variant",
            "prb": 61.0,
            "sinr": 3.0,
            "latency": round(max(30.0, baseline_latency * 1.8), 3),
            "throughput": round(max(1.0, baseline_throughput * 0.42), 3),
            "throughput_trend": "falling",
            "handover_failures": 25,
            "neighbor_prb": 55.0,
            "multi_cell": False,
            "data_origin": "simu5g_seeded_controlled_failure",
        },
        {
            "timestamp": 3,
            "cell_id": "Simu5G_Cell_D",
            "scenario": "backhaul_bottleneck_controlled_variant",
            "prb": 65.0,
            "sinr": 16.0,
            "latency": round(max(72.0, baseline_latency * 4.0), 3),
            "throughput": round(max(1.0, baseline_throughput * 0.50), 3),
            "throughput_trend": "falling",
            "handover_failures": 6,
            "neighbor_prb": 63.0,
            "multi_cell": True,
            "data_origin": "simu5g_seeded_controlled_failure",
        },
        {
            "timestamp": 4,
            "cell_id": "Simu5G_Cell_E",
            "scenario": "mobility_failure_controlled_variant",
            "prb": 78.0,
            "sinr": 11.0,
            "latency": round(max(36.0, baseline_latency * 2.0), 3),
            "throughput": round(max(1.0, baseline_throughput * 0.62), 3),
            "throughput_trend": "falling",
            "handover_failures": 36,
            "neighbor_prb": 43.0,
            "multi_cell": False,
            "data_origin": "simu5g_seeded_controlled_failure",
        },
    ]

    df = pd.DataFrame(rows)
    df["neighbor_imbalance"] = (df["prb"] - df["neighbor_prb"]).abs() > 25
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    args = parser.parse_args()

    raw = load_raw(args.raw)
    catalog = create_metric_catalog(raw, args.catalog)
    print(f"[OK] Metric catalog saved: {args.catalog} ({len(catalog)} unique metric rows)")

    processed = build_sentient_rows(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(args.out, index=False)

    print(f"[OK] SENTIENT RAN RCA CSV saved: {args.out}")
    print(processed)


if __name__ == "__main__":
    main()
