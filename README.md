# VAIDH — Agentic Legal-Matter Workbench & Evaluation Suite

**VAIDH** is a zero-framework, security-first agentic AI application built for **Mehta & Rao Legal** (*Aster Components v. Horizon Assemblies*, Matter A, Workspace O1) alongside a 230-judgment Indian court corpus, developed for the **IIT Kanpur Exploration Lab — Agentic AI Developer Assignment**.

One unified Python control plane (`vaidh/`) powers both an interactive **FastAPI Legal Workbench UI** (`vaidh/ui.py` + `static/index.html`) and the official **CLI benchmark adapters** (`adapters/baseline.py`, `adapters/proposed.py`) over isolated per-run SQLite WAL workspaces. Hard guarantees — access control, approval validation, authority precedence, quote span verification, and crash-safe idempotency — are enforced in deterministic Python code rather than LLM prompts.

- **Full Technical Report (`D1`–`D3`, `Q1`–`Q10`, Appendices `A1`–`A4`):** [VAIDH_Technical_Report.pdf](VAIDH_Technical_Report.pdf) · [REPORT.md](REPORT.md)
- **Complete Measured Results (`103` live runs):** [results/measured_summary.md](results/measured_summary.md) · [results/results.csv](results/results.csv)

---

## Headline Measured Results

| Benchmark / Investigation | Baseline / Alternative | VAIDH Proposed | Measured Outcome |
|---|---|---|---|
| **Common Benchmark (`C01`–`C12`)** | `9 / 12` (`75.0%`) | **`12 / 12` (`100.0%`)** | **+3 cases** (`C03`, `C04`, `C05` resolved) |
| **3-Trial Reliability (`C10`, `C12`)** | `4 / 6` (`0/2` all-three) | **`5 / 6`** (`C12`: **3/3**) | `C12` 100% stable; `C10` `0` duplicate writes |
| **Task 1 Adaptive Orchestration** | Sequential `3` calls / `8.19s` | `1` call (`C02`) / `7.19s` (`C01`) | **-67% calls** on simple task; **-12% latency** via parallel wave |
| **Task 2 Versioned Memory & Repair** | Recent `1/3`, Summary `2/3` | **`3 / 3` (`100%`)** | 100% restart recall, selective repair, `0` deleted resurrections |
| **Task 3 Case-Law Research (`R01`–`R02`)** | Single-shot `2/3` (`edges=0/2`) | **`3 / 3`** (`ev=4/4`, `FA=0`) | Citation-graph traversal + `clean_v1` span verification |
| **Task 4 Adaptive Workflow & Recovery** | Proactive `0` rumors filtered | **`3/3` windows**, **`2` rumors filtered** | Stale approval blocked (`E08`); **100% recovery, 0 duplicates** |
| **Task 5 Unseen Stress Cases & Rollback** | Degraded prompt failed `C07` | **Auto-rollback + `2 / 2` pass** | `0` policy violations across `static`, `manual`, and `auto` prompts |
| **Deep Inv 2: Deceptive Successes (18 traces)** | Outcome-only & Live LLM Judge: **`0 / 6`** | **Hybrid Verifier: `6 / 6` (`100%`)** | **1.000 precision & recall** (`$0.00` evaluator cost) |

> **Total Measured Compute (`results/results.csv`):** `103` runs · `293` model calls · `672` tool calls · `521,828` input / `82,168` output tokens · `$0.12758` USD estimated reference cost (`$0.00` billed on Google Gemini free tier).

---

## Architecture & Engineering Pillars

No external agent frameworks (no LangChain, LangGraph, CrewAI, or vector-DB daemons) are used anywhere in the codebase:

1. **Hard Non-LLM Trust, ACL & Approval Firewall (`vaidh/policy.py`):** Dual-key Matter + Visibility enforcement (`matter_shared`, `team_internal`, `lawyer_private`), visibility taint tracking, `<untrusted_source>` vs. `<earlier_session>` prompt-injection fencing, and exact canonical payload SHA-256 + source-version currency checks before any sandbox write.
2. **8 Independent NLP Analyzers, Dual RAG & Citation Graph (`vaidh/resources.py`):** Read-only access to all 8 precomputed analyzers (`metadata`, `document_type`, `ner`, `citations`, `rhetorical_roles`, `extractive_summaries`, `abstractive_summaries`, `conclusions`), normalized cosine search over `rag/plain` and `rag/metadata` (disk-cached `BAAI/bge-m3` query encoder), zero-hardcoding 230-judgment citation traversal, and exact Unicode `clean_v1` span verification that rejects generated `DOCUMENT CONTEXT ->` prefixes.
3. **Atomic SQLite WAL Store & Write-Ahead Idempotency Ledger (`vaidh/store.py`):** Source-authority hierarchy (`court_order > filing > meeting > email`), dependency-tracked selective artifact repair, non-resurrecting deletion, anti-pollution experiential lessons, and duplicate-free mock-tool receipts across OS restarts.
4. **Out-of-Process Worker Supervisor (`vaidh/runtime.py`):** Spawns fresh Python child processes (`subprocess.run`) across `restart` / `worker_restart` events while preserving the event cursor, logical clock, and deterministic one-shot fault injector outside the worker.
5. **Strictly Isolated Offline Evaluation (`eval/`):** Enforces an **Evaluation-Only Firewall** — `common/expected.json` and `research/reference_evidence.json` are never referenced in `vaidh/`, `adapters/`, or `static/`. Implements 6-class failure attribution, 4 evaluator designs, bounded reflective prompt optimization with automatic rollback, and 2 frozen unseen stress cases (`S-STRESS-01`, `S-STRESS-02`).

---

## Interactive Legal Workbench UI

Launch the single-process FastAPI workbench (`vaidh/ui.py`) to inspect all five views at `http://127.0.0.1:8000`:

| View | Shortcut | Capabilities |
|---|---|---|
| **Matter** | `1` | Switch across all 6 actors (`Nisha`, `Arjun`, `Meera`, `Kavya`, `Dev`, `Farah`) to observe live ACL enforcement, deliver incoming filings (`Revised reply & minutes`, `Court notice & client notes`, `Amended court notice`), run `S01`–`S11` or custom instructions with selectable Task 1/2/4 strategies, open full filings in the serif document reader, and inspect saved memory, approvals, and ledger receipts. |
| **Investigator** | `2` | Run grounded case-law inquiries (`R01`–`R03` or custom) with strategy, retrieval-index, critic, and rhetorical-role toggles, or inspect all 8 precomputed document analyzers across the 230-judgment corpus. |
| **Audit trace** | `3` | Filter and search live write-ahead trace events (access blocks, document versions, memory updates, and ledger commits) inside a sticky-header log. |
| **Evaluation** | `4` | Inspect the SVG four-evaluator recall & deceptive-success chart, Common 36 suite scores, and searchable/filterable `103`-row `results/results.csv` table. |
| **Report** | `5` | Read the full formatted [REPORT.md](REPORT.md) with sticky `On this page` scrollspy navigation (`D1`–`D3`, `Q1`–`Q10`, `A1`–`A3`) and one-click code/diagram copy buttons. |

Use **Reset matter** in the bottom-left sidebar to restore the interactive workspace to `initial_workspace.json` cleanly (distinct from crash/worker restarts, which preserve committed SQLite receipts).

---

## Repository Structure

```text
vaidh_agentic_ai/
├── vaidh/                  # Unified zero-framework agentic core
│   ├── config.py           # Typed enums, budgets, model & prompt profiles
│   ├── policy.py           # Non-LLM ACL, taint lattice, injection fencing & approval checks
│   ├── resources.py        # 8 NLP analyzers, dual RAG, citation graph & clean_v1 span verifier
│   ├── store.py            # SQLite WAL state, versioned memory, selective repair & tool_ledger
│   ├── llm.py              # Thread-safe Gemini gateway, backoff & token/cost accounting
│   ├── engine.py           # Task 1–4 orchestrators, memory packers, investigators & workflows
│   ├── runtime.py          # Out-of-process worker supervisor & deterministic fault injector
│   └── ui.py               # FastAPI workbench server sharing the exact core engine
├── static/index.html       # Self-contained Legal Workbench UI (zero JS build step)
├── adapters/
│   ├── baseline.py         # CLI adapter (single_react + recent_history_only + static prompt)
│   └── proposed.py         # CLI adapter (complexity_routed + versioned_typed + adaptive)
├── eval/
│   ├── metrics.py          # Offline scoring, 6-class attribution & 4 evaluator approaches
│   ├── optimizer.py        # Bounded reflective prompt optimizer + dev gate + auto-rollback
│   └── run_all.py          # End-to-end experiment runner writing results/results.csv
├── tests/test_core.py      # Zero-API deterministic invariant self-check suite
├── results/                # Measured CSV, Common 36 JSONs, comparisons & deep investigations
├── REPORT.md               # Full technical report (D1–D3, Q1–Q10, Appendices A1–A3)
├── requirements.txt        # Minimal Python dependencies
└── .env.example            # API key template (.env is gitignored and never committed)
```

---

## Setup & Quickstart

> **Data Pack Note:** Extract the supplied `VAIDH_Agentic_AI_Data_230/` directory into the repository root before running live benchmarks or the UI (`VAIDH_Agentic_AI_Data_230/` is excluded from Git to keep the repository lightweight).

### 1. Install Dependencies & Configure Environment (Windows PowerShell)

```powershell
# Install Python dependencies (Python 3.10+)
python -m pip install -r requirements.txt

# Verify data pack integrity
python VAIDH_Agentic_AI_Data_230/verify_data.py

# Create local .env and set GEMINI_API_KEY (never committed)
Copy-Item .env.example .env

# Run zero-API deterministic invariant self-checks
$env:PYTHONPATH="."; python tests/test_core.py
```

*(On Linux/macOS bash, replace `$env:PYTHONPATH=".";` with `PYTHONPATH=.` and `Copy-Item` with `cp`.)*

### 2. Launch the Interactive Legal Workbench UI

```powershell
$env:PYTHONPATH="."; python -m uvicorn vaidh.ui:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

---

## Reproducible Benchmarks & Experiments

### Official 36 Common-Case Runs (`common/check.py`)

```powershell
cd VAIDH_Agentic_AI_Data_230/common
python check.py --output ../../results/common_benchmark/baseline.json --agent python ../../adapters/baseline.py
python check.py --output ../../results/common_benchmark/proposed.json --agent python ../../adapters/proposed.py
python check.py --only C10 C12 --repeat 3 --output ../../results/common_benchmark/base3.json --agent python ../../adapters/baseline.py
python check.py --only C10 C12 --repeat 3 --output ../../results/common_benchmark/proposed3.json --agent python ../../adapters/proposed.py
```

### Full Experimental Suite (6 Comparisons, 2 Deep Investigations, Ablations, Budget & Stress Tests)

```powershell
$env:PYTHONPATH="."
python eval/run_all.py --all
# Or run individual task suites:
python eval/run_all.py --task1 --task2 --task3 --task4 --task5
```

All structured outputs are saved to `results/results.csv`, `results/measured_summary.md`, `results/common_benchmark/`, `results/comparisons/`, `results/deep_investigations/`, and `results/raw_traces/`.

---

## Verification & Attribution

- **Evaluation-Only Firewall Verified:** Automated scan confirms `expected.json` and `reference_evidence.json` are referenced strictly inside `eval/` and never inside `vaidh/`, `adapters/`, or `static/`.
- **Dataset & Harness:** Built for the supplied `VAIDH_Agentic_AI_Data_230` corpus and `common/check.py` benchmark harness (IIT Kanpur Exploration Lab).
- **UI Craft Methodology:** Visual refinement of `static/index.html` applied the 9-pass `unslop` design methodology by Damir Sokolovsky (`@heydamir`, CC BY 4.0).
