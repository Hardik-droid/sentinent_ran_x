# SENTIENT RAN X - Project Handoff

This document summarizes the current state of the `sentient-ran` project, including what is implemented, how to run it, and where key outputs are stored.

## 1) Project Scope

SENTIENT RAN X is a GPU-ready telecom assistant and demo platform that combines:

- Grounded RAG for 3GPP / O-RAN Q&A
- TeleQnA benchmark runner and MCQ answering flow
- KPI-based anomaly RCA
- Causal graph visualization
- Digital twin healing simulation
- Usage-adaptive model/retrieval logging
- Simu5G-to-RCA scenario adapter

## 2) Current Runtime Status

- Streamlit app runs from project venv at:
  - `http://127.0.0.1:8501`
- CUDA is enabled on RTX 4050 in project environment.
- Chroma index is built and populated.
- TeleQnA question bank is loaded from nested folder structure.
- Simu5G raw export is converted to RCA-ready scenarios.

## 3) Implemented Fixes and Enhancements

### Environment and CUDA

- Fixed venv mismatch issues by standardizing app execution through:
  - `d:\RAG TELE\sentient-ran\venv\Scripts\python.exe`
- Installed CUDA-enabled PyTorch build in project venv.
- Verified CUDA availability with `test_cuda.py`.

### Reliability and Error Handling

- Added guards to prevent Q&A/MCQ generation when evidence index is empty.
- Added bounded generation controls for interactive inference to avoid indefinite spinner behavior.
- Added clearer user-facing warnings for missing resources.

### Data and Indexing

- Included `data/raw_docs` in ingestion source folders.
- Rebuilt vector index from available telecom docs.
- Confirmed indexed chunk count in app sidebar.

### TeleQnA

- TeleQnA loader supports recursive JSON/JSONL discovery under `data/teleqna`.
- Added cache invalidation by file signature and reload button in UI.
- Confirmed parsing of:
  - `data/teleqna/TeleQnA/telecom_5g_oran_rag_2000_mcq_bank.json`

### Simu5G Integration

- Added adapter module:
  - `src/simu5g_adapter.py`
- Converts:
  - `data/simu5g/raw_results/simu5g_raw.csv`
- Produces:
  - `data/simu5g/metric_catalog.csv`
  - `data/simu5g/simu5g_failure_scenarios.csv`
- RCA tab now supports loading Simu5G scenarios from generated CSV.

### UI and Demo Presentation

- Upgraded app visuals for judge-facing presentation:
  - custom CSS theme
  - cleaner hero/header
  - metric cards
  - answer and evidence panels
  - improved RCA/healing presentation
  - adaptation log dashboard instead of raw JSON
- Replaced major raw JSON dumps in UI with structured visual components.

## 4) Key Files

- Main app:
  - `app.py`
- Core modules:
  - `src/retriever.py`
  - `src/hybrid_search.py`
  - `src/reranker.py`
  - `src/tele_llm.py`
  - `src/validator.py`
  - `src/usage_adaptive.py`
  - `src/rca_engine.py`
  - `src/digital_twin.py`
  - `src/healing_agent.py`
  - `src/teleqna_loader.py`
  - `src/simu5g_adapter.py`
- Configuration:
  - `src/config.py`
- Scripts:
  - `build_index.py`
  - `run_eval.py`
  - `setup_project.py`
  - `test_cuda.py`

## 5) Data Layout

Expected important paths:

- TeleQnA:
  - `data/teleqna/TeleQnA/telecom_5g_oran_rag_2000_mcq_bank.json`
- Simu5G raw input:
  - `data/simu5g/raw_results/simu5g_raw.csv`
- Simu5G processed outputs:
  - `data/simu5g/metric_catalog.csv`
  - `data/simu5g/simu5g_failure_scenarios.csv`

## 6) Runbook

From project root:

```powershell
cd "d:\RAG TELE\sentient-ran"
.\venv\Scripts\activate
python setup_project.py
python build_index.py --reset
python -m src.simu5g_adapter
streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

## 7) Demo Flow for Judges

Recommended live walkthrough:

1. 3GPP / O-RAN Q&A tab: show grounded answer and evidence quality cards.
2. TeleQnA Benchmark tab: show loaded question count and one MCQ answer.
3. Anomaly RCA tab: select Simu5G scenario and run RCA.
4. Digital Twin Healing tab: run healing and show before/after KPI table.
5. Causal Graph tab: show diagnosis-specific causal chain.
6. Adaptation Log tab: show workflow mix and model routing history.

## 8) Output Artifacts

Generated artifacts include:

- `results/retrieval_metrics.json`
- `results/teleqna_eval.csv`
- `results/adaptation_log.json`
- `results/healing_simulation_results.json`

## 9) Constraints and Notes

- Simu5G failure scenarios are controlled seeded variants for demo RCA; they are not real operator incident logs.
- Healing is sandbox-only and does not execute live network actions.
- GPU behavior depends on launching the app with project venv, not root venv.

## 10) Quick Health Checks

```powershell
python test_cuda.py
python -c "from src.teleqna_loader import load_teleqna; print(len(load_teleqna()))"
python -c "from src.retriever import TelecomVectorStore; print(TelecomVectorStore().count())"
```
