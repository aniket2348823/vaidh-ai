# VAIDH Agentic AI — Legal Matter Assistant & Experimental Workbench

Integrated agentic AI prototype for **Mehta & Rao Legal (Aster Components v. Horizon Assemblies)** built for the IIT Kanpur Exploration Lab Agentic AI Developer Assignment.

- **Full Technical Report (Q1–Q10 & D1–D3):** [REPORT.md](REPORT.md)
- **Measured Results Table:** [results/measured_summary.md](results/measured_summary.md) & [results/results.csv](results/results.csv)

> **Data Pack Note:** Extract the supplied `VAIDH_Agentic_AI_Data_230/` folder into the repository root before running live benchmarks or the UI (`VAIDH_Agentic_AI_Data_230` is excluded from Git to keep the repository lightweight).

## Architecture Overview

One unified configurable engine (`vaidh/`) serves both the **CLI benchmark adapters** (`adapters/baseline.py`, `adapters/proposed.py`) and the **FastAPI Web Workbench** (`vaidh/ui.py`) over isolated per-run SQLite WAL workspaces:

- **Non-LLM Trust, ACL & Approval Firewall (`vaidh/policy.py`):** Enforces BOTH matter scope and visibility class (`matter_shared`, `team_internal`, `lawyer_private`), visibility taint propagation, prompt-injection data fencing, and exact payload + source-version currency checks on every write.
- **8 Independent NLP Units & Dual RAG (`vaidh/resources.py`):** Read-only unit interfaces (`metadata`, `document_type`, `ner`, `citations`, `rhetorical_roles`, `extractive_summaries`, `abstractive_summaries`, `conclusions`), normalized cosine search over `rag/plain` and `rag/metadata` (disk-cached `BAAI/bge-m3` query encoder), programmatic 230-case citation-graph traversal, and exact Unicode span verification (rejecting generated `DOCUMENT CONTEXT ->` prefixes).
- **Atomic SQLite Store & Write-Ahead Idempotency Ledger (`vaidh/store.py`):** Authority-tiered versioned memory (`court_order > filing > meeting > email`), dependency-tracked selective artifact repair, gated experiential lessons, and duplicate-free mock-tool receipts surviving real OS process restarts.
- **Out-of-Process Worker Supervisor (`vaidh/runtime.py`):** Spawns fresh Python child processes across `restart` / `worker_restart` events while keeping event cursor and one-shot fault controls outside the worker.
- **Strictly Isolated Offline Evaluation (`eval/`):** Only `eval/metrics.py` reads `common/expected.json` and `research/reference_evidence.json`; agent, tools, memory, and prompt optimizer never access them.

## Setup

```powershell
# 1. Install dependencies (Python 3.10+)
python -m pip install -r requirements.txt

# 2. Verify data pack integrity
python VAIDH_Agentic_AI_Data_230/verify_data.py

# 3. Configure API key (copy template and add GEMINI_API_KEY or OPENAI_API_KEY)
Copy-Item .env.example .env

# 4. Run zero-API deterministic invariant self-checks
$env:PYTHONPATH="."; python tests/test_core.py
```

## Run the Interactive UI

```powershell
$env:PYTHONPATH="."; python -m uvicorn vaidh.ui:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`. Use **Reset Workspace** in the top bar for a clean reset to `initial_workspace.json` (distinct from worker restarts which preserve committed mock-tool receipts).

## Reproducible Benchmark & Experiment Commands

### 1. Official 36 Common-Case Runs (`common/check.py`)
```powershell
cd VAIDH_Agentic_AI_Data_230/common
python check.py --output ../../results/common_benchmark/baseline.json --agent python ../../adapters/baseline.py
python check.py --output ../../results/common_benchmark/proposed.json --agent python ../../adapters/proposed.py
python check.py --only C10 C12 --repeat 3 --output ../../results/common_benchmark/base3.json --agent python ../../adapters/baseline.py
python check.py --only C10 C12 --repeat 3 --output ../../results/common_benchmark/proposed3.json --agent python ../../adapters/proposed.py
```

### 2. All 6 Comparisons, 2 Deep Investigations, Ablations, Reduced-Budget & Custom Stress Cases
```powershell
$env:PYTHONPATH="."
python eval/run_all.py --all
# Or individually:
python eval/run_all.py --task1 --task2 --task3 --task4 --task5
```

Outputs are written to `results/results.csv`, `results/comparisons/`, `results/deep_investigations/`, `results/common_benchmark/`, and `results/raw_traces/`.
