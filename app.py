from __future__ import annotations

import json
import html
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.config import TARGET_KPIS, RESULTS_DIR, DATA_DIR, DEFAULT_TELE_LLM, INTERACTIVE_MAX_NEW_TOKENS
from src.query_router import route_query
from src.usage_adaptive import UsageAdaptiveLayer
from src.retriever import TelecomVectorStore
from src.hybrid_search import HybridRetriever
from src.reranker import Reranker
from src.tele_llm import TeleLLMManager
from src.generator import build_prompt
from src.validator import check_faithfulness
from src.teleqna_loader import load_teleqna, format_mcq, answer_letter, correct_option_text
from src.evaluator import run_teleqna_eval, extract_predicted_answer
from src.rca_engine import run_rca
from src.recommendation_engine import recommend
from src.causal_graph import build_causal_graph, plot_causal_graph
from src.healing_agent import heal

SIMU5G_SCENARIOS_PATH = Path("data/simu5g/simu5g_failure_scenarios.csv")
TELEQNA_DIR = DATA_DIR / "teleqna"

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
  --ran-bg: #071013;
  --ran-panel: #10191d;
  --ran-muted: #a7b4bb;
  --ran-text: #f8fafc;
  --ran-lime: #a3e635;
  --ran-cyan: #38bdf8;
  --ran-coral: #fb7185;
  --ran-amber: #fbbf24;
}

.stApp {
  background:
    linear-gradient(90deg, rgba(56, 189, 248, 0.07) 1px, transparent 1px),
    linear-gradient(rgba(163, 230, 53, 0.055) 1px, transparent 1px),
    radial-gradient(circle at 76% 8%, rgba(56, 189, 248, 0.16), transparent 28%),
    linear-gradient(145deg, #071013 0%, #0b1216 52%, #0f1719 100%);
  background-size: 44px 44px, 44px 44px, auto, auto;
  color: var(--ran-text);
  font-family: 'Manrope', sans-serif;
}

h1, h2, h3 {
  font-family: 'Manrope', sans-serif;
  letter-spacing: 0;
}

h1 {
  font-weight: 800;
  font-size: 3.4rem !important;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #111a1f 0%, #0b1216 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}

.stTabs [data-baseweb="tab-list"] {
  gap: 10px;
  border-bottom: 1px solid rgba(255,255,255,0.12);
}

.stTabs [data-baseweb="tab"] {
  height: 48px;
  padding: 0 16px;
  border-radius: 8px 8px 0 0;
  color: var(--ran-muted);
  font-weight: 700;
}

.stTabs [aria-selected="true"] {
  color: #061014 !important;
  background: linear-gradient(135deg, var(--ran-lime), var(--ran-cyan));
}

.stButton > button {
  border: 1px solid rgba(163, 230, 53, 0.38);
  background: linear-gradient(135deg, #a3e635 0%, #38bdf8 100%);
  color: #061014;
  border-radius: 8px;
  font-weight: 800;
  box-shadow: 0 14px 30px rgba(56, 189, 248, 0.16);
}

.stTextArea textarea,
.stNumberInput input,
.stSelectbox [data-baseweb="select"] {
  background: rgba(16, 25, 29, 0.92);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 8px;
}

.hero-strip,
.answer-panel,
.evidence-card,
.metric-card,
.notice-panel,
.mcq-panel {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(16, 25, 29, 0.88);
  border-radius: 8px;
  padding: 18px 20px;
}

.hero-strip {
  border-color: rgba(163, 230, 53, 0.22);
  background: linear-gradient(135deg, rgba(16, 25, 29, 0.94), rgba(10, 36, 40, 0.9));
  margin: 10px 0 24px 0;
}

.hero-strip small {
  color: var(--ran-lime);
  font-weight: 800;
  text-transform: uppercase;
}

.answer-panel {
  border-left: 4px solid var(--ran-cyan);
  font-size: 1.02rem;
  line-height: 1.65;
}

.metric-card strong {
  display: block;
  color: var(--ran-muted);
  font-size: 0.76rem;
  text-transform: uppercase;
  margin-bottom: 8px;
}

.metric-card span {
  display: block;
  color: var(--ran-text);
  font-size: 1.7rem;
  font-weight: 800;
}

.confidence-high { border-left: 4px solid var(--ran-lime); }
.confidence-medium { border-left: 4px solid var(--ran-amber); }
.confidence-low { border-left: 4px solid var(--ran-coral); }

.evidence-card {
  margin-bottom: 12px;
}

.evidence-card b {
  color: var(--ran-cyan);
}

.evidence-card p,
.muted-copy {
  color: var(--ran-muted);
}

code, pre {
  font-family: 'IBM Plex Mono', monospace !important;
}
</style>
"""

st.set_page_config(page_title="SENTIENT RAN X", page_icon="📡", layout="wide")


st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_store():
    return TelecomVectorStore()


@st.cache_resource
def get_hybrid():
    return HybridRetriever(get_store())


@st.cache_resource
def get_reranker():
    return Reranker()


@st.cache_resource
def get_llm():
    return TeleLLMManager()


@st.cache_resource
def get_adaptive():
    return UsageAdaptiveLayer()


@st.cache_data
def cached_teleqna(_signature: tuple):
    return load_teleqna()


def teleqna_file_signature() -> tuple:
    if not TELEQNA_DIR.exists():
        return ()
    files = sorted(list(TELEQNA_DIR.rglob("*.json")) + list(TELEQNA_DIR.rglob("*.jsonl")))
    return tuple((str(path.relative_to(TELEQNA_DIR)), path.stat().st_size, int(path.stat().st_mtime)) for path in files)


@st.cache_data
def cached_simu5g_scenarios():
    if not SIMU5G_SCENARIOS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(SIMU5G_SCENARIOS_PATH)


def render_metric_card(label: str, value: str, css_class: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card {css_class}">
          <strong>{html.escape(label)}</strong>
          <span>{html.escape(value)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_answer(answer: str) -> None:
    safe_answer = html.escape(answer).replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="answer-panel">
          {safe_answer}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_faithfulness(validation: dict) -> None:
    score = float(validation.get("faithfulness_score", 0.0))
    confidence = str(validation.get("confidence", "low")).lower()
    supported = validation.get("supported", [])
    unsupported = validation.get("unsupported", [])
    confidence_class = f"confidence-{confidence}" if confidence in {"high", "medium", "low"} else "confidence-low"

    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric_card("Evidence confidence", confidence.title(), confidence_class)
    with col2:
        render_metric_card("Faithfulness score", f"{score:.0%}")
    with col3:
        render_metric_card("Claims checked", str(len(supported) + len(unsupported)))

    if unsupported:
        with st.expander("Claims that need better source support", expanded=False):
            for item in unsupported[:6]:
                st.markdown(f"- {html.escape(str(item))}")
    if supported:
        with st.expander("Supported claims", expanded=False):
            for item in supported[:6]:
                st.markdown(f"- {html.escape(str(item))}")


def render_evidence(ranked: list[dict]) -> None:
    for index, item in enumerate(ranked, 1):
        meta = item.get("metadata", {})
        source_type = meta.get("source_type") or meta.get("source") or "Telecom evidence"
        filename = meta.get("filename") or "source document"
        score = item.get("rerank_score", item.get("score", 0))
        text = str(item.get("text", "")).strip()
        preview = html.escape(text[:900] + ("..." if len(text) > 900 else ""))
        st.markdown(
            f"""
            <div class="evidence-card">
              <b>Source {index}</b> &nbsp; {html.escape(str(source_type))} / {html.escape(str(filename))}
              <div class="muted-copy">Evidence score: {float(score):.3f}</div>
              <p>{preview}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_mcq(item: dict) -> None:
    question = html.escape(str(item.get("question", "")))
    options = "".join(f"<li>{html.escape(str(option))}</li>" for option in item.get("options", []))
    st.markdown(
        f"""
        <div class="mcq-panel">
          <h3>{question}</h3>
          <ol>{options}</ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_json_like(title: str, payload: dict) -> None:
    st.markdown(f"#### {title}")
    for key, value in payload.items():
        st.markdown(
            f"""
            <div class="evidence-card">
              <b>{html.escape(str(key).replace("_", " ").title())}</b>
              <p>{html.escape(str(value))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_snapshot(kpi: dict, title: str = "KPI Snapshot") -> None:
    st.markdown(f"#### {title}")
    fields = [
        ("PRB Utilization", f"{float(kpi.get('prb', 0)):.1f}%"),
        ("SINR", f"{float(kpi.get('sinr', 0)):.1f} dB"),
        ("Latency", f"{float(kpi.get('latency', 0)):.1f} ms"),
        ("Handover Failures", str(kpi.get("handover_failures", "N/A"))),
        ("Neighbor PRB", f"{float(kpi.get('neighbor_prb', 0)):.1f}%"),
        ("Trend", str(kpi.get("throughput_trend", "unknown")).title()),
    ]
    cols = st.columns(3)
    for index, (label, value) in enumerate(fields):
        with cols[index % 3]:
            render_metric_card(label, value)


def render_healing_result(result: dict) -> None:
    if "error" in result:
        st.error(result["error"])
        return

    action = str(result.get("selected_action", "No action selected"))
    risk = str(result.get("risk", "Unknown"))
    improvement = float(result.get("expected_latency_improvement_ms", 0))
    rollback = str(result.get("rollback", "Manual review required"))

    cols = st.columns(3)
    with cols[0]:
        render_metric_card("Selected action", action)
    with cols[1]:
        render_metric_card("Latency improvement", f"{improvement:.1f} ms")
    with cols[2]:
        render_metric_card("Risk", risk)

    st.markdown(
        f"""
        <div class="notice-panel">
          <strong>Rollback plan</strong>
          <p>{html.escape(rollback)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    simulation = result.get("simulation", {})
    before = simulation.get("before", {})
    after = simulation.get("after", {})
    if before and after:
        rows = []
        for key in ["prb", "sinr", "latency", "throughput_trend"]:
            before_value = before.get(key, "N/A")
            after_value = after.get(key, "N/A")
            rows.append({
                "KPI": key.replace("_", " ").title(),
                "Before": before_value,
                "After": after_value,
            })
        st.markdown("#### Before vs After Simulation")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if result.get("sandbox_only"):
        st.caption("Sandbox only. No production network action is executed.")


def render_adaptation_log(log: dict) -> None:
    query_distribution = log.get("query_distribution", {})
    keyword_distribution = log.get("keyword_distribution", {})
    model_history = log.get("model_history", [])
    fasting_events = log.get("fasting_events", [])

    total_events = sum(int(value) for value in query_distribution.values()) if query_distribution else 0
    boost_text = ", ".join(list(keyword_distribution.keys())[:3]) if keyword_distribution else "None yet"

    cols = st.columns(4)
    with cols[0]:
        render_metric_card("Dominant workflow", str(log.get("dominant_type", "qa")).title())
    with cols[1]:
        render_metric_card("Tracked events", str(total_events))
    with cols[2]:
        render_metric_card("Fasting mode", "On" if log.get("fasting_mode") else "Off")
    with cols[3]:
        render_metric_card("Retrieval focus", boost_text)

    st.markdown("#### Workflow Mix")
    if query_distribution:
        mix_df = pd.DataFrame(
            [{"Workflow": key.title(), "Count": value} for key, value in query_distribution.items()]
        )
        st.bar_chart(mix_df.set_index("Workflow"))
    else:
        st.markdown('<div class="notice-panel">No adaptation events have been recorded yet.</div>', unsafe_allow_html=True)

    st.markdown("#### Retrieval Keywords")
    if keyword_distribution:
        keyword_df = pd.DataFrame(
            [{"Keyword": key, "Mentions": value} for key, value in keyword_distribution.items()]
        ).sort_values("Mentions", ascending=False)
        st.dataframe(keyword_df, use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="notice-panel">No retrieval keywords have been learned yet.</div>', unsafe_allow_html=True)

    st.markdown("#### Model Routing History")
    if model_history:
        history_rows = []
        for item in model_history:
            history_rows.append({
                "Workflow": str(item.get("query_type", "")).title(),
                "Selected Model": item.get("selected_model", ""),
                "Retrieval Boosts": ", ".join(item.get("retrieval_boosts", [])),
                "Fasting Mode": "On" if item.get("fasting_mode") else "Off",
            })
        st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="notice-panel">No model routing decisions have been recorded yet.</div>', unsafe_allow_html=True)

    if fasting_events:
        st.markdown("#### Fasting Events")
        st.dataframe(pd.DataFrame(fasting_events), use_container_width=True, hide_index=True)


if "last_rca" not in st.session_state:
    st.session_state.last_rca = None
if "last_kpi" not in st.session_state:
    st.session_state.last_kpi = None

store = get_store()
hybrid = get_hybrid()
reranker = get_reranker()
llm = get_llm()
adaptive = get_adaptive()

with st.sidebar:
    st.title("📡 SENTIENT RAN X")
    st.caption("RTX 4050 recommended model")
    st.code(DEFAULT_TELE_LLM)
    st.subheader("CUDA Status")
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        st.success(torch.cuda.get_device_name(idx))
        st.write(f"Allocated: {torch.cuda.memory_allocated(idx)/(1024**3):.2f} GB")
        st.write(f"Reserved:  {torch.cuda.memory_reserved(idx)/(1024**3):.2f} GB")
    else:
        st.error("CUDA unavailable — running on CPU")
    st.write(f"Indexed chunks: {store.count()}")
    if st.button("Resource fasting: unload Tele-LLM"):
        llm.unload()
        st.warning("Tele-LLM unloaded and CUDA cache cleared.")

st.markdown(
    """
    <div class="hero-strip">
      <small>Evidence-grounded RAN intelligence</small>
      <h1>SENTIENT RAN X</h1>
      <p>3GPP and O-RAN retrieval, TeleQnA benchmarking, anomaly RCA, causal graphs, and sandbox healing in one GPU-ready demo.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "1. 3GPP / O-RAN Q&A",
    "2. TeleQnA Benchmark",
    "3. Anomaly RCA",
    "4. Causal Graph",
    "5. Digital Twin Healing",
    "6. KPI Dashboard",
    "7. Adaptation Log",
])

with tabs[0]:
    st.header("3GPP / O-RAN Q&A")
    question = st.text_area("Ask a telecom question", value="What is the role of near-RT RIC in O-RAN?", height=100)
    if st.button("Run grounded RAG", key="qa_btn"):
        if store.count() == 0:
            st.warning("No indexed evidence found. Add telecom documents to the data folders and run `python build_index.py --reset` before using grounded RAG.")
            st.stop()
        qtype = route_query(question)
        event = adaptive.record_event(question, qtype)
        candidates = hybrid.search(question, top_k=20, retrieval_boosts=event.retrieval_boosts)
        ranked = reranker.rerank(question, candidates, top_k=5)
        if not ranked:
            st.warning("No relevant evidence was retrieved. Rebuild the index after adding source documents.")
            st.stop()
        prompt = build_prompt(question, ranked)
        with st.spinner("Generating with Tele-LLM..."):
            answer = llm.generate(prompt, model_name=event.selected_model, max_new_tokens=INTERACTIVE_MAX_NEW_TOKENS)
        validation = check_faithfulness(answer, ranked)
        st.subheader("Answer")
        render_answer(answer)
        st.subheader("Evidence Quality")
        render_faithfulness(validation)
        st.subheader("Retrieved Evidence")
        render_evidence(ranked)

with tabs[1]:
    st.header("TeleQnA Benchmark")
    teleqna_signature = teleqna_file_signature()
    if st.button("Reload TeleQnA files", key="reload_teleqna"):
        cached_teleqna.clear()
        st.rerun()
    data = cached_teleqna(teleqna_signature)
    col_a, col_b = st.columns(2)
    with col_a:
        render_metric_card("Loaded questions", f"{len(data):,}")
    with col_b:
        render_metric_card("Detected files", str(len(teleqna_signature)))
    if teleqna_signature:
        with st.expander("Detected TeleQnA files"):
            for file_name, size, _ in teleqna_signature:
                st.write(f"{file_name} ({size:,} bytes)")
    if data:
        idx = st.number_input("Question index", min_value=0, max_value=max(len(data)-1, 0), value=0, step=1)
        item = data[int(idx)]
        render_mcq(item)
        if st.button("Answer this MCQ", key="mcq_one"):
            if store.count() == 0:
                st.warning("No indexed evidence found. Run `python build_index.py --reset` before answering TeleQnA items.")
                st.stop()
            q = format_mcq(item)
            event = adaptive.record_event(q, "benchmark")
            candidates = hybrid.search(q, top_k=20, retrieval_boosts=event.retrieval_boosts)
            ranked = reranker.rerank(q, candidates, top_k=5)
            if not ranked:
                st.warning("No relevant evidence was retrieved. Rebuild the index after adding source documents.")
                st.stop()
            from src.generator import build_mcq_prompt
            prompt = build_mcq_prompt(item["question"], item.get("options", []), ranked)
            ans = llm.generate(prompt, model_name=event.selected_model, max_new_tokens=INTERACTIVE_MAX_NEW_TOKENS)
            pred = extract_predicted_answer(ans)
            render_answer(ans)
            result_col1, result_col2 = st.columns(2)
            with result_col1:
                render_metric_card("Predicted answer", pred or "N/A")
            st.write("Gold:", answer_letter(item["answer"]), "—", correct_option_text(item))
        limit = st.slider("Benchmark limit", 5, 100, 20, 5)
        if st.button("Run TeleQnA evaluation", key="eval_btn"):
            with st.spinner("Running benchmark. This can take time on RTX 4050."):
                result = run_teleqna_eval(hybrid, reranker, llm, adaptive, limit=int(limit))
            metric_cols = st.columns(len(result["metrics"]) or 1)
            for metric_col, (name, value) in zip(metric_cols, result["metrics"].items()):
                with metric_col:
                    label = str(name).replace("_", " ").title()
                    display = f"{float(value):.0%}" if isinstance(value, (int, float)) else str(value)
                    render_metric_card(label, display)
    else:
        st.warning("No TeleQnA questions could be parsed. Put JSON/JSONL files anywhere under `data/teleqna`, then click `Reload TeleQnA files`.")

with tabs[2]:
    st.header("Anomaly RCA")
    simu5g_df = cached_simu5g_scenarios()
    selected_simu5g = None
    if not simu5g_df.empty:
        labels = [
            f"{row.scenario} | {row.cell_id} | {row.data_origin}"
            for row in simu5g_df.itertuples(index=False)
        ]
        selected_label = st.selectbox("Load Simu5G scenario", ["Manual KPI input"] + labels)
        if selected_label != "Manual KPI input":
            selected_simu5g = simu5g_df.iloc[labels.index(selected_label)].to_dict()
            st.caption("Controlled failure variants are Simu5G-seeded demo scenarios, not real operator failures.")
    else:
        st.info("No Simu5G RCA scenarios found. Run `python -m src.simu5g_adapter` after copying `data/simu5g/raw_results/simu5g_raw.csv`.")
    defaults = selected_simu5g or {
        "prb": 93.0,
        "sinr": 15.0,
        "latency": 42.0,
        "handover_failures": 18,
        "neighbor_prb": 47.0,
        "throughput_trend": "falling",
        "multi_cell": False,
        "neighbor_imbalance": True,
    }
    col1, col2, col3 = st.columns(3)
    with col1:
        prb = st.number_input("PRB utilization (%)", 0.0, 100.0, float(defaults.get("prb", 93.0)))
        sinr = st.number_input("SINR (dB)", -30.0, 40.0, float(defaults.get("sinr", 15.0)))
    with col2:
        latency = st.number_input("Latency (ms)", 0.0, 500.0, float(defaults.get("latency", 42.0)))
        handover = st.number_input("Handover failures", 0, 1000, int(defaults.get("handover_failures", 18)))
    with col3:
        neighbor_prb = st.number_input("Neighbor PRB (%)", 0.0, 100.0, float(defaults.get("neighbor_prb", 47.0)))
        trend_options = ["stable", "falling", "rising"]
        default_trend = str(defaults.get("throughput_trend", "falling"))
        throughput_trend = st.selectbox(
            "Throughput trend",
            trend_options,
            index=trend_options.index(default_trend) if default_trend in trend_options else 1,
        )
        multi_cell = st.checkbox("Multiple cells affected", value=bool(defaults.get("multi_cell", False)))
        neighbor_imbalance = st.checkbox("Neighbor imbalance", value=bool(defaults.get("neighbor_imbalance", True)))
    if st.button("Run RCA", key="rca_btn"):
        kpi = {
            "prb": prb,
            "sinr": sinr,
            "latency": latency,
            "throughput_trend": throughput_trend,
            "neighbor_prb": neighbor_prb,
            "handover_failures": handover,
            "multi_cell": multi_cell,
            "neighbor_imbalance": neighbor_imbalance,
        }
        if selected_simu5g:
            kpi["cell_id"] = selected_simu5g.get("cell_id")
            kpi["scenario"] = selected_simu5g.get("scenario")
            kpi["data_origin"] = selected_simu5g.get("data_origin")
        adaptive.record_event(json.dumps(kpi), "rca")
        rca = run_rca(kpi)
        rec = recommend(rca["diagnosis"])
        st.session_state.last_rca = rca
        st.session_state.last_kpi = kpi
        rca_col1, rca_col2 = st.columns(2)
        with rca_col1:
            render_metric_card("Diagnosis", rca["diagnosis"])
        with rca_col2:
            render_metric_card("Confidence", rca["confidence"])
        render_json_like("Evidence Trail", {
            "Matched evidence": ", ".join(rca["evidence"]),
            "Rejected alternative": rca["rejected_alternative"],
        })
        render_json_like("Safe Recommendation", rec)

with tabs[3]:
    st.header("Evidence Causal Graph")
    options = ["Congestion", "RF Interference", "Backhaul Bottleneck", "Mobility / Load-Balancing Issue"]
    default_idx = 0
    if st.session_state.last_rca and st.session_state.last_rca.get("diagnosis") in options:
        default_idx = options.index(st.session_state.last_rca["diagnosis"])
        st.info(f"Auto-selected from last RCA result: **{options[default_idx]}**")
    diagnosis = st.selectbox("Diagnosis", options, index=default_idx)
    graph = build_causal_graph(diagnosis)
    st.plotly_chart(plot_causal_graph(graph), use_container_width=True)

with tabs[4]:
    st.header("Digital Twin Healing Sandbox")
    if st.session_state.last_rca and st.session_state.last_kpi:
        diagnosis = st.session_state.last_rca["diagnosis"]
        kpi = st.session_state.last_kpi
    else:
        diagnosis = "Congestion"
        kpi = {"prb": 93, "sinr": 15, "latency": 42, "throughput_trend": "falling", "neighbor_prb": 47}
    render_metric_card("Diagnosis under review", diagnosis)
    render_kpi_snapshot(kpi, "Before KPI")
    if st.button("Run sandbox healing", key="heal_btn"):
        adaptive.record_event(f"heal {diagnosis}", "healing")
        result = heal(diagnosis, kpi)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "healing_simulation_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        render_healing_result(result)

with tabs[5]:
    st.header("KPI Dashboard")
    metrics_path = RESULTS_DIR / "retrieval_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = {k: 0 for k in TARGET_KPIS}
    df = pd.DataFrame([{"Metric": k, "Target": v, "Measured": metrics.get(k, 0)} for k, v in TARGET_KPIS.items()])
    st.dataframe(df, use_container_width=True)
    st.bar_chart(df.set_index("Metric")[["Target", "Measured"]])

with tabs[6]:
    st.header("Adaptation Log")
    log = adaptive.get_log()
    render_adaptation_log(log)
