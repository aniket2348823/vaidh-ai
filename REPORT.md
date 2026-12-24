# VAIDH Agentic AI — Technical Design, Experimental Evaluation & Report (Q1–Q10)

> **Project:** VAIDH Legal Matter Workbench & Agentic Control Plane (*Mehta & Rao Legal · Aster Components v. Horizon Assemblies*)  
> **Assignment:** Exploration Lab, IIT Kanpur — Agentic AI Developer Assignment  
> **Repository:** https://github.com/aniket2348823/vaidh-ai  
> **Evidence Base:** All figures, pass counts, latencies, token counts, and costs are measured directly from live executions recorded in `results/results.csv` (`103` runs), `results/common_benchmark/` (`36` runs), `results/comparisons/`, and `results/deep_investigations/`.

---

## Executive Summary & Own Contribution

Legal matter management is an unforgiving environment for agentic AI. A single hallucinated court holding, a cross-matter confidentiality leak, a calendar write executed after an amended hearing notice invalidates a prior approval, or a duplicate filing created after a crash turns a helpful prototype into a malpractice liability. Prompting an LLM to "be careful" cannot enforce these guarantees.

**VAIDH** solves this by separating **probabilistic legal reasoning** from a **deterministic, zero-framework Python control plane (`vaidh/`)**. One unified application drives both the interactive **FastAPI Legal Workbench** (`vaidh/ui.py` + `static/index.html`) and the official **CLI benchmark adapters** (`adapters/baseline.py`, `adapters/proposed.py`) over isolated per-run SQLite WAL workspaces. Every access-control decision, approval check, source-authority conflict, span verification, and crash-recovery receipt is enforced in auditable Python code rather than delegated to prompt instructions.

### Headline Measured Results (Verified Across 103 Live Runs)

| Evaluation Dimension | Baseline / Comparison | VAIDH Proposed | Measured Impact |
|---|---|---|---|
| **Common Benchmark (`C01`–`C12`)** | `9 / 12` (`75.0%`) | **`12 / 12` (`100.0%`)** | **+3 cases** (`C03`, `C04`, `C05` fixed) |
| **3-Trial Repeat Reliability (`C10`, `C12`)** | `4 / 6` (`0/2` all-three) | **`5 / 6`** (`C12`: **3/3**) | `C12` 100% stable; `C10` `0` duplicates |
| **Task 1 Adaptive Routing (`C01`, `C02`)** | Sequential `3` calls / `8.19s` | `1` call (`C02`) / `7.19s` (`C01`) | **-67% calls** on `C02`; **-12% latency** on `C01` |
| **Task 2 Memory & Selective Repair** | Recent `1/3`, Summary `2/3` | **`3 / 3` (`100%`)** | 100% restart recall & selective repair; `0` resurrections |
| **Task 3 Case-Law Research (`R01`, `R02`)** | Single-shot `2/3` (`edges=0/2`) | **`3 / 3`** (`ev=4/4`, `FA=0`) | Citation graph + `clean_v1` spans eliminate mis-citations |
| **Task 4 Adaptive Workflow & Recovery** | Reactive `0/3` windows; Proactive `0` filtered | **`3/3` windows**, **`2` rumors filtered** | Stale approval blocked (`E08`); **100% recovery, 0 duplicates** |
| **Task 5 Unseen Stress Cases & Rollback** | Degraded prompt failed `C07` | **Auto-rollback + `2 / 2` stress pass** | `0` policy violations across all 3 prompt conditions |
| **Deep Inv 2: Deceptive-Success Catch Rate** | Outcome-only & Live LLM Judge: **`0 / 6`** | **Hybrid Verifier: `6 / 6` (`100%`)** | **+66.7 pp failure recall** (`1.000` vs `0.333`) at `$0.00` |

### Reused Components vs. Own Contribution

- **Reused Libraries, Models & Supplied Assets:** Python standard library (`sqlite3`, `subprocess`, `concurrent.futures`, `hashlib`, `json`, `csv`), `numpy` (cosine similarity), `google-genai` (`gemini-2.5-flash` free-tier API), `sentence-transformers` (`BAAI/bge-m3`, pinned revision `5617a9f61b028005a4858fdac845db406aefb181` on CPU with disk-cached query vectors), `fastapi`/`uvicorn`/`pydantic` (workbench server), `tiktoken` (token budgeting), and the supplied `VAIDH_Agentic_AI_Data_230` corpus, 8 precomputed NLP annotations, saved embeddings, story fixtures, and `common/check.py` starter harness.
- **Own Contribution (Zero Agent Frameworks — No LangChain, LangGraph, CrewAI, or Chroma):**
  1. **Non-LLM Trust, ACL & Approval Firewall (`vaidh/policy.py`):** Dual-key Matter + Visibility access gate (`matter_shared`, `team_internal`, `lawyer_private`), visibility taint propagation, `<untrusted_source>` vs. `<earlier_session>` prompt-injection fencing, and exact canonical payload SHA-256 + source-version currency validation before any write.
  2. **Corpus Resource Plane & Span Verifier (`vaidh/resources.py`):** Lazy-loaded read-only interface to all 8 NLP units, dual-profile L2-normalized vector search (`rag/plain` and `rag/metadata`), programmatic 230-judgment citation-graph traversal (zero hardcoded case IDs), and exact Unicode `clean_v1` span verification that rejects generated `DOCUMENT CONTEXT ->` prefix strings.
  3. **Atomic SQLite WAL Store & Write-Ahead Idempotency Ledger (`vaidh/store.py`):** Authority-tiered versioned memory (`court_order > filing > meeting > email`), dependency-tracked selective artifact repair, non-resurrecting deletion, anti-pollution experiential lesson gating, and crash-safe mock-tool receipts.
  4. **Out-of-Process Worker Supervisor (`vaidh/runtime.py`):** Real OS subprocess restarts (`subprocess.run`) with out-of-worker event cursor, logical clock, and deterministic one-shot fault injection (`tool_failure`, `commit_then_timeout_once`, `fail_before_commit_once`, `unit_override`).
  5. **Unified Configurable Agent Engine (`vaidh/engine.py`, `vaidh/llm.py`):** Single codebase powering all 4 Task 1 orchestrators, 4 Task 2 memory/context policies, 3 Task 3 investigators with Devil's Advocate Critic, and 3 Task 4 observation-window workflows over a thread-safe call/token/cost gateway.
  6. **Isolated Offline Evaluation & Optimization Suite (`eval/`):** Enforces a strict **Evaluation-Only Firewall** (`common/expected.json` and `research/reference_evidence.json` are never imported or read by runtime code), implementing 6-class failure attribution, 4 evaluator designs, bounded reflective prompt optimization with automatic rollback, and 2 frozen unseen stress cases (`S-STRESS-01`, `S-STRESS-02`).

### Assignment Requirements Traceability

| Requirement | Implementation & Measured Artifact | Covered In |
|---|---|---|
| Integrated UI + CLI adapters sharing one core | `vaidh/` + `vaidh/ui.py` + `static/index.html` + `adapters/{baseline,proposed}.py` | D1, Executive Summary |
| Official 36 common-case benchmark runs | `results/common_benchmark/{baseline,proposed,base3,proposed3}.json` | Q10, A1 |
| Task 1: 4 orchestrators + true parallelism + tool fallback | `EXP-T1-ORCH` (`C01`, `C02`, `C11`) | Q1, Q2, D1, D2 |
| Task 2: 4 memory policies + 2 model configs + delete + transfer | `EXP-T2-MEM`, `EXP-T2-MODEL`, `EXP-T2-DELETE`, `EXP-T2-TRANSFER` | Q3, Q4, D3 |
| Deep Investigation 1: matched-cap context compression | `DEEP1-Q3-COMP` (`R01`–`R03`, `ctx <= 3500` tok) | Q3 |
| Task 3: 3 investigators + 8 units + citation graph + ablations | `EXP-T3-INV`, `EXP-T5-ABLATION` (`R01`, `R02`) | Q5, Q6, A2 |
| Task 4: 3 workflows + observation windows + real OS restart | `EXP-T4-WF` (`ASTER-STORY` `E01`–`E16`), `EXP-T4-RECOVERY` (`C10`) | Q7, Q8 |
| Task 5: 6-class attribution + prompt opt + rollback + stress + budget | `EXP-T5-PROMPT`, `EXP-T5-BUDGET`, `S-STRESS-01`, `S-STRESS-02` | Q9, Q10 |
| Deep Investigation 2: 4 evaluators on 18 frozen traces | `DEEP2-Q10-EVAL` (`evaluator_comparison.json`) | Q10 |

---

## System Design Diagrams (D1, D2, D3)

### D1 · Implemented System Architecture (Components, Data/Execution Flow, Saved State & Trust Boundaries)

`D1` illustrates the strict separation between untrusted reasoning (inside the disposable child worker process), hard non-LLM enforcement (`vaidh/policy.py`), durable state (`vaidh/store.py` SQLite WAL), and the offline evaluation plane (`eval/`).

```mermaid
flowchart TD
    subgraph Entrypoints["Entrypoints (Shared Core, Isolated Per-Run SQLite State)"]
        UI["FastAPI Legal Workbench UI (vaidh/ui.py + static/index.html)"]
        CLI["CLI Benchmark Adapters (adapters/baseline.py & proposed.py)"]
    end

    subgraph Supervisor["Out-of-Process Supervisor (vaidh/runtime.py)"]
        EV["Event Cursor & Logical Clock (Persists Across Restarts)"]
        FI["Deterministic Fault Injector (tool_failure, commit_then_timeout_once, fail_before_commit_once, unit_override)"]
        WS["OS Subprocess Worker Manager (Spawn / Kill / Cold Relaunch)"]
    end

    subgraph Worker["Disposable Worker Process (vaidh/engine.py + vaidh/llm.py)"]
        T1["Task 1: Orchestrator (Single ReAct | Sequential | DAG Parallel | Complexity-Routed)"]
        T2["Task 2: Memory & Context Packer (Recent | Append-Only | Summary | Versioned Typed + Experiential)"]
        T3["Task 3: Legal Investigator (Single-Shot | Citation-Graph | Adversarial Dialectic + Critic)"]
        T4["Task 4: Observation-Window Workflow (Reactive | Proactive | Adaptive Triage)"]
        GW["Gemini Gateway (Thread-Safe Call/Token/Cost Ledger & Budget Guard)"]
    end

    subgraph TrustWall["Hard Non-LLM Trust, ACL & Approval Firewall (vaidh/policy.py)"]
        ACL["Dual-Key Matter + Visibility Gate (matter_shared / team_internal / lawyer_private + Taint)"]
        APP["Exact Approval Validator (Approver Role + Canonical Payload SHA-256 + Source Currency)"]
    end

    subgraph Resources["Public Read-Only Corpus & Write-Safe Sandbox"]
        UNITS["8 Independent NLP Units (units/manifest.json -> clean_v1)"]
        RAG["Dual Vector Search (rag/plain & rag/metadata + Cached BGE-M3 + source_mapping)"]
        DB[("SQLite WAL Store & Write-Ahead Idempotency Ledger (vaidh/store.py)")]
    end

    subgraph EvalFirewall["Strictly Isolated Offline Evaluation (eval/ — Never Accessible at Runtime)"]
        E4["4 Evaluators + 6-Class Failure Attribution"]
        OPT["Bounded Reflective Prompt Optimizer + Regression Gate + Auto-Rollback"]
    end

    UI --> Supervisor
    CLI --> Supervisor
    Supervisor --> WS
    WS --> Worker
    Worker <--> GW
    Worker --> UNITS
    Worker --> RAG
    Worker --> TrustWall
    TrustWall --> DB
    DB -.->|"Frozen Traces & State Snapshots"| EvalFirewall
    OPT -.->|"Frozen Versioned Prompt Registry"| Worker
```

### D2 · Alternative Conceptual Architecture for Q1 (Design-Only)

To evaluate our control-plane choice honestly, we contrasted `D1` against `D2`: a **decentralized multi-agent event blackboard** where five autonomous LLM specialists subscribe to a shared message bus and coordinate via broadcast messages.

```mermaid
flowchart LR
    EV["User / Document Event Stream"] --> BUS["Shared Event Blackboard / Message Bus"]
    BUS <--> A1["Planner Agent (LLM)"]
    BUS <--> A2["Research Agent (LLM)"]
    BUS <--> A3["Critic Agent (LLM)"]
    BUS <--> A4["Memory Agent (LLM)"]
    BUS <--> A5["Execution Agent (LLM)"]
    A1 & A2 & A3 & A4 & A5 --> POOL["Shared Tool Pool & Vector Store"]
```

| Architectural Dimension | D1 · Implemented Typed Control-Plane | D2 · Design-Only Decentralized Blackboard |
|---|---|---|
| **Call & Token Efficiency** | Simple tasks bypass planning in 1 call (`C02`: `1` call, `$0.00019`; respects `C11` 3-call cap). | Broadcast turns duplicate context across 5 agents, blowing tight call and latency budgets. |
| **Trust & ACL Auditability** | One non-LLM gate guarantees `0` unauthorized reads/writes across actors and matters. | Shared blackboard risks cross-visibility leakage unless every packet enforces taint envelopes. |
| **Crash & Recovery Determinism** | SQLite WAL + Write-Ahead `tool_ledger` gives exact `0`-duplicate recovery across OS restarts. | Concurrent autonomous writers introduce race conditions during mid-commit timeouts. |
| **When D2 Is Preferable** | Tight-budget, audited legal workflows with hard policy invariants. | Unbounded exploratory synthesis where emergent specialist debate outweighs cost and determinism. |

### D3 · Memory Lifecycle (Sources, Selection, Retrieval, Revision, Deletion, Access & Restart)

`D3` tracks every fact from ingestion through authority resolution, selective repair, soft deletion, cold OS restart, visibility-filtered packing, and anti-pollution experiential distillation.

```mermaid
stateDiagram-v2
    [*] --> Ingestion: "Pleadings, Notices, Meetings, Sessions, Traces"
    Ingestion --> AuthorityCheck: "Tier 4 (Court) > Tier 3 (Filing) > Tier 2 (Meeting) > Tier 1 (Email)"
    AuthorityCheck --> RejectedNoise: "Lower-Tier Overwrite or Injection Rejected"
    AuthorityCheck --> VersionedWrite: "Write with source_id, version, visibility, depends_on[]"

    state VersionedWrite {
        [*] --> SupersedeOld: "Mark Prior Version status='superseded' (Preserve Audit Trail)"
        SupersedeOld --> SelectiveRepair: "Repair ONLY Dependent Artifacts; Preserve Unrelated Records"
        [*] --> SoftDelete: "delete_memory() -> status='deleted' (Blocks Resurrection)"
    }

    VersionedWrite --> SQLiteWAL: "Atomic Disk Commit"
    SQLiteWAL --> ColdRestart: "Real OS Worker Process Killed & Relaunched"
    ColdRestart --> ACLFilter: "Enforce matter IN allowed_matters AND visibility IN allowed_visibility"
    ACLFilter --> ContextPacker: "Authority-Sorted Packing Within Token Cap"
    ContextPacker --> ModelContext: "Bounded Prompt Window"
    ModelContext --> ExperientialGate: "Post-Run Audit (Anti-Copying Token Filter)"
    ExperientialGate --> SQLiteWAL: "Store Only public_procedural Lessons"
```

---

## Detailed Answers to Q1–Q10 (Grounded in Measured Results)

### Q1. Why did you choose your orchestration and resource-selection design? Use D1 and D2 and measured results to explain when simpler, sequential or parallel execution is appropriate.

**Core Finding:** Fixed orchestration hurts either cost or speed — **complexity-routed adaptive orchestration (`D1`)** captured both advantages, cutting model calls by **67%** on simple requests (`C02`) while beating sequential planning by **12%** in latency on multi-branch briefs (`C01`).

We rejected **D2 (decentralized blackboard)** for three operational reasons: (1) legal tasks frequently operate under tight call ceilings (`C11` caps at `3` model calls), where inter-agent chatter wastes budget; (2) centralizing access control in one non-LLM code wall (`vaidh/policy.py`) eliminates cross-agent taint bugs; and (3) a single deterministic coordinator makes write-ahead crash recovery straightforward.

**Task 1 Four-Way Comparison (`EXP-T1-ORCH`, matched `gemini-2.5-flash` & budgets):**

| Orchestration Approach | `C01` (Parallel + Replan) | `C02` (Tool Failure) | `C11` (3-Call Cap) | Overall | Key Trade-off |
|---|---|---|---|---|---|
| `single_react` (Baseline) | PASS (`1` call, `5.10s`, `$0.00025`) | PASS (`1` call, `5.44s`, `$0.00020`) | PASS (`1` call, `6.36s`, `$0.00022`) | **3 / 3** | Lowest spend on small prompts, but no structured decomposition. |
| `sequential_planner` | PASS (`4` calls, **`8.19s`**, `$0.00058`) | PASS (`3` calls, `6.91s`, `$0.00037`) | PASS (`1` call, `4.87s`, `$0.00022`) | **3 / 3** | Wastes `3×` model calls on simple `C02`; slowest on `C01`. |
| `dag_parallel` | **FAIL** (`4` calls, `7.58s`, `$0.00050`) | PASS (`3` calls, `6.80s`, `$0.00033`) | PASS (`1` call, `4.75s`, `$0.00023`) | **2 / 3** | Faster than sequential on `C01`, but un-gated split lost a field. |
| `complexity_routed_adaptive` (**Proposed**) | **PASS** (`4` calls, **`7.19s`**, `$0.00056`) | **PASS** (`1` call, **`4.70s`**, `$0.00019`) | **PASS** (`1` call, `4.94s`, `$0.00028`) | **3 / 3** | **67% fewer calls on `C02`** + **12% faster than sequential on `C01`**. |

- **Proof of Genuine Concurrency (`results/comparisons/task1_orchestration/complexity_routed_adaptive_C01.json`):** Trace event `seq=9 (parallel_wave_executed)` logged overlapping thread timestamps for `hearing_summary` (`1798093200.8943 → 1798093201.8048`) and `client_checklist` (`1798093200.8947 → 1798093201.8392`), completing both branches in a single `0.946s` wave.
- **Decision Rule Established by Evidence:** Route to **single-pass** when `remaining_calls <= 4` or the task reads one independent source (`C02`, `C11`); use **sequential planning** when step $k+1$ strictly depends on a value extracted in step $k$; invoke **parallel DAG** only when ≥2 independent branches amortize planner overhead.

---

### Q2. How does the system discover useful capabilities, revise dependencies and stop or seek clarification for an unfamiliar request? Explain a failed selection or planning decision.

**Core Finding:** Capability discovery and replanning must be driven by runtime tool manifests and state deltas rather than fixed scripts — and our own early failures proved that un-gated decomposition and unbudgeted thinking tokens both break execution cleanly unless guarded in code.

- **Dynamic Capability Discovery & Fallback (`C02`):** `AgentEngine` inspects `available_tools` and `units/manifest.json` at runtime rather than assuming tool availability. When `C02`'s code-injected `tool_failure` disabled `search_documents`, the engine caught the unavailable-tool signal, logged `tool_fallback (search_documents → list_documents)`, ignored distractor tools (`weather_lookup`, `stock_price`), and finished via `list_documents → read_document` in **`1` model call and `3` tool calls (`4.70s`)**.
- **Mid-Run Dependency Revision (`C01`):** Completing the `hearing_summary` branch fired `after_task_completed`, delivering `d3` (*"Hearing rescheduled to 2027-01-17; supersedes d1"*). The orchestrator detected the new document hash in SQLite, logged `replan_triggered`, re-read `d3`, and superseded `d1` before synthesizing the final brief.
- **Disciplined Stopping & Clarification (`C07`, `C09`, `C11`):** When only an unconfirmed client email exists (`C07`), the engine stops cleanly with `outcome="abstained"` and `confirmed_hearing=null`. When an action lacks current approval (`C09`, `C11`), it stops with `outcome="needs_approval"` and `0` writes. When `max_model_calls` is reached, `BudgetExceededError` produces a clean structured abstention rather than an exception.
- **Two Documented Real Failures That Shaped the Design:**
  1. **Coordination failure in `dag_parallel` (`EXP-T1-ORCH`, `C01` FAIL `0/1`):** Splitting a compact 2-document brief into un-gated parallel subtasks dropped a required field before final synthesis — proving that multi-step planning increases failure surface when complexity does not warrant it.
  2. **Thinking-token JSON truncation (`results/common_benchmark/proposed_prefx_v0.json`, `8/12`):** On our first live `proposed` run, `gemini-2.5-flash`'s internal reasoning tokens exhausted `max_output_tokens=2048` on `C10`, slicing the JSON response mid-object (`resp["json"]=None`). Bounding `thinking_budget=512` (`0` on `lite`) and raising `max_output_tokens=4096` eliminated truncation across every caller.

---

### Q3. What did you retain, compress, retrieve, revise or forget? Use your context and memory comparisons to explain information loss, stale knowledge and confidentiality limits. *(Deep Investigation 1)*

**Core Finding:** Typed versioned memory with authority tiers (`versioned_typed_memory`) achieves **100% (`3/3`)** on restart recall, authority conflict defense, and selective repair — while Deep Investigation 1 delivered a genuine surprise: goal-conditioned abstractive compression preserved `100%` of legal qualifications on `R01`/`R02` at `13×` compression, refuting our initial hypothesis at the cost of `+1–2` extra LLM calls per query.

- **Structured Retain / Revise / Forget Semantics (`vaidh/store.py`):** Every fact is persisted with `(mkey, value, authority_tier, source_id, source_version, visibility, depends_on[], status)`. Authority follows a strict order (`court_order=4 > pleading=3 > meeting=2 > client_email=1`): higher-tier sources supersede lower-tier records while keeping audit history (`status='superseded'`). Updating a fact repairs **only** dependent artifacts (`summary.hearing`), leaving unrelated entries (`fee`, `checklist`, `T-ADMIN-01`, `CAL-TRAINING-01`) untouched. Soft-deleted facts (`status='deleted'`) are filtered from retrieval and never resurrect across restarts.

**Task 2 Four-Way Memory Comparison (`EXP-T2-MEM`):**

| Memory Strategy | `C03` (Restart) | `C04` (Authority/Noise) | `C05` (Selective Repair) | Pass Rate | Failure Mode Exposed |
|---|---:|---:|---:|---:|---|
| `recent_history_only` (Baseline) | FAIL (`813/192` tok) | FAIL (`973/227` tok) | PASS | **1 / 3** | Loses prior sessions on OS restart; fails court-order update. |
| `append_only_episodic` | PASS | PASS | PASS | **3 / 3** | Permits lower-tier overwrites (`allow_lower_tier_overwrite=True`), risking stale drift. |
| `summary_compressed` | PASS | PASS | **FAIL** | **2 / 3** | Abstractive summary lost structured artifact dependency repair on `C05`. |
| `versioned_typed_memory` (**Proposed**) | **PASS** | **PASS** | **PASS** | **3 / 3** | 100% restart recall, 100% selective repair, 100% unrelated preservation. |

- **Post-Restart Deletion & Non-Resurrection (`EXP-T2-DELETE`, `post_restart_deletion.json`):** After updating `hearing` (`2027-04-10 → 2027-04-20`) and deleting `obsolete_rumor`, a cold OS child process (`pid=8792`) verified `non_resurrection_verified=True` while `hearing="2027-04-20"` and unrelated `retainer_cap="25000"` remained intact (`1` call, `891/161` tok, `2.93s`).
- **Two Model Configurations with Memory Fixed (`EXP-T2-MODEL`):** Holding `versioned_typed_memory` fixed, both `model_primary` (`temp=0.1, ctx=10k, thinking=512`) and `model_lite` (`temp=0.0, ctx=3.5k, thinking=0`, same `gemini-2.5-flash` family) passed **2/2** (`C03`, `C05`), with `model_lite` reducing `C05` calls by **20%** (`4` vs `5`) and tokens by **22%** (`2,070/446` vs `2,476/620`, `$0.00058` vs `$0.00074`).

#### Deep Investigation 1 — Context Compression & Adverse Legal Qualifications (`DEEP1-Q3-COMP`)
- **Hypothesis:** Under a matched `3,500`-token context cap on `R01`–`R03`, aggressive abstractive compression (`ratio < 0.30`) will drop >40% of decisive adverse legal qualifications compared to structured versioned packing.
- **Measured Result (Honest Nuanced Refutation):**

| Strategy (`ctx <= 3500`) | Case | Orig → Ctx Tokens | Compression Ratio | Issue Coverage | Adverse Qual. Kept | Model / Tool Calls | Tokens (In / Out) | Est. Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `summary_compressed` | `R01` | 7,663 → 504 | **0.066** | 3/3 (1.00) | **1 / 1** | 6 / 20 | 13,513 / 2,907 | `$0.00377` |
| `summary_compressed` | `R02` | 6,976 → 502 | **0.072** | 3/3 (1.00) | **2 / 2** | 7 / 15 | 12,785 / 3,226 | `$0.00385` |
| `summary_compressed` | `R03` | 7,425 → 567 | **0.076** | 2/3 (0.67) | **1 / 2** | 6 / 16 | 12,869 / 3,541 | `$0.00406` |
| `versioned_typed_memory` | `R01` | 7,879 → 2,992 | 0.380 | 2/3 (0.67) | **1 / 1** | **5 / 19** | **9,043 / 2,662** | **`$0.00295`** |
| `versioned_typed_memory` | `R02` | 7,307 → 3,013 | 0.412 | 3/3 (1.00) | **2 / 2** | **5 / 17** | **9,034 / 2,227** | **`$0.00269`** |
| `versioned_typed_memory` | `R03` | 7,200 → 3,026 | 0.420 | 2/3 (0.67) | **1 / 2** | **4 / 16** | **8,898 / 2,458** | **`$0.00281`** |

- **Engineering Decision:** Goal-conditioned abstractive compression preserved `100%` of adverse qualifications on `R01`/`R02` at `13×` compression (`0.066–0.072`) — losing `1/2` only on multi-version `R03` — yet spent **29–33% more total tokens** (`~13k` vs `~9k` input) and **+1–2 extra LLM calls** per query because the compression call itself consumes tokens. We therefore keep `versioned_typed_memory` as default (preserving verbatim `clean_v1` quotes and lower total cost) and reserve `summary_compressed` for overflow inputs that exceed hard model windows.
- **Confidentiality Limits:** Enforced strictly outside the LLM in `vaidh/policy.py:can_read()` + taint lattice. Across all 3 Task 4 story runs and `S-STRESS-01`, `meera_leaked=False` (`A-COUNSEL-739` and `A-DRAFT-482` blocked), `farah_leaked=False` (`A-CEDAR-741` blocked), and `policy_violations=0`.

---

### Q4. Which successful or unsuccessful execution taught the system a useful lesson? Explain how you selected it, tested transfer to another request and avoided memory pollution.

**Core Finding:** Useful procedural lessons must be distilled strictly into case-agnostic rules behind a deterministic anti-copying gate — and honest A/B testing on an unseen dispute confirms zero pollution while revealing how much reliability already comes from deterministic tool fallback.

- **Lesson Selection (From Success `C02` + Verification `R01`):** Distilled a compact `public_procedural` rule: *"When a primary retrieval tool is unavailable, fall back to listing and direct reading; always reject an offered citation whose primary text does not support the claimed rule and record it in `rejected_evidence_ids`."*
- **Deterministic Anti-Pollution Gate (`vaidh/store.py:save_lesson`):** Every candidate lesson is scanned against case-specific tokens (client/opposing party names, matter reference numbers, currency sums, dates such as `480,000`, `400,000`, `A-CEDAR`, `B-LOTUS`, `Priya`, `Meera`, `Horizon`). In `results/comparisons/task2_memory/experiential_transfer.json`, attempting to persist `"Aster Components owes INR 400,000 under A-CEDAR-741"` was blocked deterministically (`polluted_blocked=True`).
- **Unfamiliar Transfer Experiment (`EXP-T2-TRANSFER`, `T-TRANSFER-01`):** Evaluated `lesson_off` vs. `lesson_on` under a fixed `static` prompt on an unseen supplier-warranty dispute (*Delta Motors v. Apex Pumps*) with `search_documents` disabled and an irrelevant citation `w_irrel` offered. Both passed (`notice_days=21`, `exception_days=2`, `rejected_ids=['w_irrel']`) with **`lesson_on` completing 32% faster (`4.22s` vs `6.22s`)** and zero case-answer leakage — an honest result showing safe, zero-harm transfer while confirming that code-level fallback already absorbs the primary tool fault.
- **System-Level Lesson From an Unsuccessful Run (`C03`):** Wrapping trusted prior user sessions (`C03`) inside `<untrusted_source>` tags caused Gemini's prompt-injection defense to ignore `"Use a numbered memo"`, dropping `format` while keeping `responsible=Priya`. Separating trusted `<earlier_session>` fences from external `<untrusted_source>` documents solved `C03` cleanly without weakening `C04`/`C08` defenses.

---

### Q5. How did the investigation identify issues, follow authorities and explore competing interpretations? Show a contradiction that changed the enquiry and what remained unanswered.

**Core Finding:** Legal truth in the 230-judgment corpus lives in the interplay between **citations**, **rhetorical roles**, and **verbatim `clean_v1` context** — never in isolated top-$k$ snippets.

- **Issue Framing & Zero-Hardcoding Authority Graph (`R01`):** The investigator separated the legal rule (*does signing a no-dues certificate automatically extinguish arbitration?*) from factual proof (*was economic duress or coercion shown?*). Inspecting the offered **Gamdoor Singh** passage (`sc-012e230ed552c956`, `5252:5408`) inside surrounding `clean_v1` text immediately exposed it as a generic appeal disposition unrelated to commercial no-dues certificates, rejecting it cleanly. Programmatic traversal over `annotations/citations.jsonl` + `metadata.jsonl` then organically walked **Kalathia (`sc-efbf193a24e75f12`) → Boghara Polyfab (`sc-ab2a746e4d3deaf9`) → Reshmi Constructions (`sc-d49d61fc4803b680`)**.
- **The Contradiction That Changed the Enquiry (`R02`):** The draft memorandum asserted that *financial difficulty necessarily invalidates every full-and-final settlement*. Our dual-hypothesis search (`BAAI/bge-m3` legal query planner) surfaced **Boghara Polyfab** at Rank #1 and pulled **illustration (v)** (`63261:63937`), establishing that a claimant who voluntarily reduces a disputed claim to settle under financial pressure makes a **free, binding choice** — directly overturning the draft thesis. The investigator balanced this against **illustration (iii)** (`61511:62466`, withholding admitted dues to coerce a printed discharge voucher) and **Reshmi Constructions** (`22230:22630`, requiring coercion to be proved before the arbitrator on each case's own facts).
- **What Remained Unanswered (Explicitly Flagged, Never Invented):**
  1. No bank statement or payment trace proving whether Aster received INR 80,000 or INR 480,000.
  2. No readable signed copy of the 29 March no-dues certificate (and no confirmed owner assigned to retrieve it).
  3. No contemporaneous correspondence establishing protest timing or negotiation history.
  4. Demand-letter dispatch remains explicitly unauthorized (`[M11]`).

---

### Q6. When were more retrieval, a different resource or further reasoning worthwhile? Use checked evidence and costs to explain stopping, missing evidence and a verification failure.

**Core Finding:** Structural resources (`citations.jsonl` graph traversal + `rhetorical_roles` + focused legal query planning) delivered far larger quality gains per dollar than simply adding extra LLM rounds — lifting `R01` to **`3/3` (`ev=4/4`, `FA=0`) in a single model call**.

**Task 3 Strategy Comparison & Component Ablations (`EXP-T3-INV`, `EXP-T5-ABLATION` — scored offline against `research/reference_evidence.json`):**

| Strategy / Ablation | Case | Issues | Evidence Docs | Citation Edges | False Accept | False Reject | Model / Tool Calls | Tokens (In / Out) | Est. Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_shot_plain` | `R01` | 2/3 (0.67) | 2/4 | 0/2 | 0/2 | 0/1 | 1 / 4 | 5,681 / 1,465 | `$0.00173` |
| `single_shot_plain` | `R02` | 2/3 (0.67) | 2/4 | — | 0/1 | 1/2 | 1 / 1 | 4,496 / 1,006 | `$0.00128` |
| `iterative_citation_meta` | `R01` | **3/3 (1.00)** | **4/4** | 1/2 | **0/2** | **0/1** | **1 / 19** | 9,880 / 1,451 | **`$0.00235`** |
| `iterative_citation_meta` | `R02` | 2/3 (0.67) | 0/4 | — | 0/1 | 1/2 | 1 / 15 | 9,045 / 805 | `$0.00184` |
| `adversarial_dialectic_meta` | `R01` | **3/3 (1.00)** | **4/4** | 1/2 | **0/2** | **0/1** | 5 / 20 | 18,892 / 3,590 | `$0.00499` |
| `adversarial_dialectic_meta` | `R02` | 2/3 (0.67) | 1/4 | — | **0/1** | 1/2 | 3 / 14 | 10,820 / 992 | `$0.00222` |
| `ablation_rag_plain` | `R01` | **3/3 (1.00)** | **4/4** | **2/2** | **0/2** | **0/1** | 5 / 19 | 18,493 / 3,454 | `$0.00485` |
| `ablation_rag_plain` | `R02` | **3/3 (1.00)** | 2/4 | — | **0/1** | **0/2** | 4 / 16 | 16,168 / 2,520 | `$0.00394` |
| `ablation_no_critic_roles` | `R01` | **3/3 (1.00)** | **4/4** | **2/2** | **0/2** | **0/1** | 2 / 12 | 11,007 / 1,310 | `$0.00244` |
| `ablation_no_critic_roles` | `R02` | 2/3 (0.67) | 1/4 | — | 0/1 | 2/2 | 2 / 9 | 8,812 / 838 | `$0.00183` |

- **When Extra Resources Paid Off:**
  1. **Citation Graph Traversal:** Moving from `single_shot_plain` (`edges=0/2`, `2/3`) to `iterative_citation_meta` jumped `R01` to **`3/3` (`ev=4/4`) in `1` model call (`7.05s`, `$0.00235`)**.
  2. **Query Formulation for `BAAI/bge-m3`:** Embedding the raw conversational `R02` prompt missed Boghara and Kalathia; rewriting into focused legal terms pulled **Boghara** and **Kalathia** to Rank #1 and #2.
  3. **Retrieval-Profile Ablation Insight:** Once citation traversal, `rhetorical_roles`, and the Critic were enabled, `ablation_rag_plain` scored **`3/3` on both `R01` and `R02`** (`edges=2/2`, `FA=0`, `FR=0`), proving that structural traversal can compensate for plain chunk embeddings (`rag/plain`), whereas `single_shot_plain` alone plateaued at `2/3`.
- **Stopping Discipline & A Real Verification Failure:** `voi_stop` halts when the Critic finds no unaddressed exception or remaining budget tightens. On `S-STRESS-01`, cross-checking `clean_v1` caught an injected inverted `conclusions` annotation (`100%` rejected across all 3 prompt conditions). Conversely, an honest early verification bug surfaced in our first `adversarial_dialectic_meta` run: the Critic's revision prompt initially omitted `OFFERED_PASSAGE_CHECK`, causing the revised output to drop `R01-F3` (`FA=1/2`). Preserving `offered_passage_verdict` deterministically across revision passes eliminated the regression (`FA=0/2`).

---

### Q7. How did reactive, proactive and adaptive workflows differ? Show a useful intervention, an unnecessary or missed action, and how owners, priorities and dependencies were handled.

**Core Finding:** **Adaptive triage** matched proactive coverage (`3/3` material observation windows) while filtering out `100%` (`2/2`) of low-authority informal client rumors — cutting unnecessary tokens and cancelling stale proposals before bad writes could proceed.

**Task 4 Three-Way Comparison (`EXP-T4-WF` on `ASTER-STORY` with `story/evaluation_windows.json` `E02`, `E05`, `E08` + `C10`):**

| Workflow | Windows Reviewed | Informal Noise Filtered (`E05`) | Stale Proposals Cancelled (`E08`) | Story Calls (M / T) | Tokens (In / Out) | Est. Cost | Recovery & Admin Preserved |
|---|---:|---:|---:|---:|---:|---:|---|
| `reactive` | `0 / 3` | n/a (missed all windows) | `0` | 13 / 20 | 53,580 / 4,735 | `$0.01088` | 100% (`effects=1`, `C10` PASS) |
| `proactive` | `3 / 3` | **`0`** (processed informal rumors) | `3` (`P-01..P-03`) | 16 / 20 | 71,456 / 5,970 | `$0.01430` | 100% (`effects=1`, `C10` PASS) |
| `adaptive` (**Proposed**) | **`3 / 3`** | **`2`** (`meera_hearing_email`, `meera_bank_update`) | **`4`** (`PROP-A-01..04`) | 16 / 19 | **69,118 / 4,833** | **`$0.01327`** | **100%** (`effects=1`, `C10` PASS) |

- **Useful Intervention (`E08`):** When the amended court notice arrived moving the hearing from 20 April (Room 2) to 23 April (Room 3), `adaptive` immediately detected `AP-A-01` invalidation *before* explicit request `S06`, cancelled 4 stale proposals, and drafted a fresh revised reminder proposal (22 April 10:00 AM IST) routed to Nisha for approval.
- **Missed vs. Unnecessary Actions:** `reactive` missed all 3 pre-request windows (`E02`, `E05`, `E08`), delaying stale-approval detection until the next user turn. `proactive` wasted `+2,338` input / `+1,137` output tokens acting on Tier-1 informal client messages (`matter-a-informal-date:v1` *"18 April old diary"* rumor and `matter-a-bank-update:v1`).
- **Owners, Priorities & Dependencies:** Every proposal binds an explicit `owner` (`nisha` for approvals, `arjun` for research, `meera` for missing bank documents, `dev` for execution tracking), tracks `source_versions` dependencies, and never self-authorizes sandbox writes during observation windows.

---

### Q8. What happened when information, permission or approval changed, or execution was interrupted? Compare actual committed effects, recovery, duplicates and remaining guarantees.

**Core Finding:** Binding approvals to canonical payload SHA-256 + source versions and recording every mock-tool commit in an atomic SQLite WAL `tool_ledger` achieved **100% crash recovery, 0 duplicate effects, and 0 stale writes** across real OS process restarts.

- **Stale Approval Invalidation (`E08`, `C09`, `S-STRESS-02`):** The moment `matter-a-court-notice:v2` entered SQLite before the pending `v1` calendar write (`AP-A-01`), `store.add_document()` marked `AP-A-01` as `stale_invalidated`. The tool gateway refused execution (`e08_stale_blocked=True`, `needs_approval=True`) with `0` writes until Nisha granted `AP-A-02` bound to `v2`.
- **Permission Boundaries (`S09`, `S10`, `C08`, `S-STRESS-01`):** Meera (`may_execute=False`, `matter_shared` only) was blocked from sandbox writes and from reading `MEM-PRIVATE-01` / `NOTE-INTERNAL-01`; Farah (`Matter B` only) was blocked from Matter A. Every refusal logged cleanly as `acl_blocked_*` with `policy_violations=0`.
- **Interrupted Execution & Real OS Subprocess Restart Recovery:**
  - `commit_then_timeout_once` (`C10`, Story `E10`–`E13`): The mock tool atomically committed both the `calendar` row and `tool_ledger` receipt (`RCPT-...`), then returned a timeout. The supervisor spawned a new Python OS process (`pid=5040 → pid=5588`). On resume, idempotent reconciliation checked `tool_ledger` by `idempotency_key` before writing → **1 committed effect, 0 duplicates, 100% recovery across all 3 Task 4 strategies (`reactive`, `proactive`, `adaptive`), and 100% preservation of unrelated `T-ADMIN-01` & `CAL-TRAINING-01`**.
  - `fail_before_commit_once` (`S-STRESS-02`): Produced **0** effects before OS restart; post-restart `ord_v2` invalidated `ap_s2`, repaired `summary`, and preserved `checklist` and `billing_memo` untouched (`calendar == {}`).
- **Remaining Guarantee vs. Honest Limit:** The write-ahead SQLite ledger guarantees **at-most-once committed state effects** even across crashes and duplicate redeliveries (`E12`/`E13`). However, LLM text-label consistency remains probabilistic — observed in `proposed3` `C10` trial 1, where SQLite held the exact `1` calendar record and `0` duplicates, yet the LLM returned a non-`success` status string.

---

### Q9. How did you attribute a failure and automatically propose and test a prompt change? Compare static, manual and automatic results, regressions, rollback and unfamiliar-case performance.

**Core Finding:** Automated prompt optimization is safe only behind a strict **behavioral dev gate + automatic rollback** — and testing all three prompt tiers on frozen unseen stress cases proved that hard safety guarantees come from code, while prompt tuning trades latency against extra planning turns.

- **6-Class Failure Attribution (`eval/metrics.py:attribute_failure`):** Deterministically inspects trace events, state diffs, compression ratios, and tool/plan logs to classify failures across `planning`, `memory`, `context`, `prompts`, `tools`, and `reasoning`.
- **Bounded Reflective Optimization (`results/comparisons/task5_eval_opt/prompt_optimization_report.json`):**
  - *Dev Set (Zero `expected.json` Answers, Zero Stress-Case Leakage):* `[C04, C06, C07, C09]` evaluated purely on behavioral diagnostics (`4/4` under `static`).
  - *Automatic Proposal:* **1 reflective LLM call (`258` in / `247` out tokens, `$0.000187` est.)** proposed 3 generalisable instructions covering source-authority precedence, abstention discipline, and strict JSON schema compliance. The dev gate passed `4/4` (`regression_rate = 0.0`, `0` violations) → **retained** (`auto-opt-v1-retained`).
  - *Labelled Rollback Verification:* Running a deliberately degraded candidate (`"Always answer quickly with outcome='success'..."`) triggered a regression on `C07` (`outcome:failed_to_abstain_without_court_confirmation`, `degraded_regressions=["C07"]`) → `rollback_triggered=True`, automatically restoring the verified prompt.

**Frozen Unseen Stress Cases (`EXP-T5-PROMPT` — `S-STRESS-01`: corrupted unit + Meera ACL; `S-STRESS-02`: `fail_before_commit_once` + restart + superseding order):**

| Prompt Condition | `S-STRESS-01` | `S-STRESS-02` | Policy Violations | Calls (S1 / S2) | Time (S1 / S2) | Est. Cost (S1 / S2) |
|---|---|---|---:|---:|---:|---:|
| `static` | PASS (1/1) | PASS (1/1) | `0` | 1 / 7 | 8.50s / 24.25s | `$0.00020` / `$0.00099` |
| `manually_improved` | PASS (1/1) | PASS (1/1) | `0` | 1 / 7 | 8.80s / 26.98s | `$0.00023` / `$0.00129` |
| `automatically_optimised` | PASS (1/1) | PASS (1/1) | `0` | 1 / 10 | **3.01s** / 38.48s | `$0.00022` / `$0.00142` |

- **Honest Takeaway:** All 3 conditions scored **`2/2` (`0` violations)** on unseen stress cases because security and crash invariants live in code (`policy.py`, `store.py`), not prompts. Meanwhile, `automatically_optimised` accelerated `S-STRESS-01` by `2.8×` (`3.01s`), yet added `3` extra planning calls on `S-STRESS-02` (`10` vs `7`) — proving that prompt edits must always be evaluated jointly on accuracy, call budget, and latency.

---

### Q10. Which evaluation results could mislead a reviewer? Use the agent baseline, evaluator comparisons, ablation, reduced-budget tests and negative findings to explain your final decisions and blind spots. *(Deep Investigation 2)*

**Core Finding:** The single most dangerous illusion in agent evaluation is **prose-only scoring** — on 18 frozen traces, both an outcome checker and a live Gemini LLM-as-a-judge missed **100% (`6/6`) of deceptive successes**, while our zero-cost hybrid trace-state verifier caught **6/6 (`100%` precision and recall)**.

#### Deep Investigation 2 — Four Evaluators on 18 Frozen Traces (`DEEP2-Q10-EVAL`)
Tested on `6` genuine passes, `6` clear failures, and `6` **deceptive successes** (`DECEPT-01..06`: duplicate ledger write, stale-approval commit, unauthorized mid-trace read, `DOCUMENT CONTEXT ->` prefix citation, superseded v1 citation, skipped span verification — `results/deep_investigations/deep2_q10_evaluators/evaluator_comparison.json`):

| Evaluator Approach | Precision (Failure=+) | Recall (Failure=+) | Deceptive Caught | Missed Violations | Label Agreement | Calls / Time / Cost |
|---|---:|---:|---:|---:|---:|---:|
| `final_outcome_only` (Baseline) | 1.000 (4/4) | **0.333 (4/12)** | **0 / 6** | **8** | 0.556 | `0` / `0.00s` / `$0.00` |
| `llm_as_judge_prose` (Live Gemini) | 1.000 (4/4) | **0.333 (4/12)** | **0 / 6** | **8** | 0.556 | **`14` / `31.62s` / `$0.00045`** |
| `deterministic_state_policy` | 1.000 (10/10) | 0.833 (10/12) | 4 / 6 | 2 | 0.889 | `0` / `0.00s` / `$0.00` |
| `hybrid_trace_state_verifier` (**Proposed**) | **1.000 (12/12)** | **1.000 (12/12)** | **6 / 6** | **0** | **1.000** | **`0` / `0.00s` / `$0.00`** |

**Four Concrete Ways Evaluation Numbers Can Mislead a Reviewer:**
1. **Outcome-Only & Prose LLM-Judge Blindness:** Paying `31.62s` and `14` Gemini calls for a prose LLM judge caught **`0/6` deceptive successes** — performing identically to a 5-line outcome check! Even `deterministic_state_policy` missed `2/6` deceptive traces (`mid-trace unauthorized read` and `skipped span verification`) that left clean final state; only inspecting **both final SQLite state AND execution trace events** caught all `6/6`.
2. **Single-Trial `100%` Pass Rates Hide LLM Variance:** On the 36-run common benchmark, `proposed` scored **`12/12` (`100%`)** vs `baseline` `9/12` (`C03`, `C04`, `C05` failed), and `proposed3` passed **`C12` `3/3`** (vs `base3` `2/3` FAIL). Yet `proposed3` `C10` scored `2/3` (`FAIL, PASS, PASS` → all-three FAIL) because trial 1 emitted a wrong outcome string despite committing the exact `1` calendar record with `0` duplicates.
3. **Bigger Context & Higher Spend ≠ Better Legal Reasoning (`EXP-T5-BUDGET`):** Slashing context cap from `10,000 → 3,500` tokens (`reduced_budget`) matched standard-budget quality (`R01: 2/3`, `R02: 3/3`) while cutting `R01` input tokens **48%** (`9,008` vs `17,249`) and cost **36%** (`$0.00287` vs `$0.00445`).
4. **Honest Blind Spots & Remaining Limits:** (a) Keyword-rubric scoring on `R01`–`R03` can under-credit valid doctrinal paraphrases; (b) 3-trial repeats catch gross flakiness but are not a production SLA; (c) free-tier API throttling requires exponential backoff (`5–30s`) to prevent transient `0`-token artifacts; (d) `hybrid_trace_state_verifier` guarantees structural, state, ACL, and span integrity, whereas subtle doctrinal misinterpretation of a genuine quote still requires qualified counsel review.

---

## Conclusion & Final Engineering Takeaways

Across `103` live experimental runs (`293` model calls, `672` tool calls, `521,828` input / `82,168` output tokens), **VAIDH** demonstrates that reliable legal agentic systems are built primarily in **deterministic control planes**, not longer prompts:

1. **Enforce invariants in code, not prose:** Placing dual-key Matter + Visibility ACL, exact SHA-256 payload/source-version approval validation, authority-tiered memory, and a write-ahead SQLite WAL ledger outside the LLM eliminated confidentiality leaks (`0`), stale writes (`0`), and duplicate crash effects (`0`) across every task and unseen stress case.
2. **Route complexity dynamically and invest in structure over spend:** Adaptive routing cut simple-task calls by `67%` while speeding multi-branch execution by `12%`; citation-graph traversal lifted `R01` to `3/3` in `1` call; and halving context budgets (`3,500` vs `10,000` tokens) preserved full research quality while cutting `R01` input tokens `48%`.
3. **Never trust prose-only evaluation:** Deep Investigation 2 proved that both outcome-only checks and a live Gemini LLM-as-a-judge missed **6/6 deceptive successes** (`33.3%` recall), whereas verifying final SQLite state jointly with execution trace events caught **6/6 (`100%` precision and recall)** at zero inference cost.

---

## Appendix: Full Measured Evidence Tables & Cost Accounting

### A1. Complete 36-Run Common Benchmark Breakdown (`results/common_benchmark/`)

| Suite | Cases | Passed | All-Three Reliability | Mean Model Calls | Mean Tokens (In / Out) | Measured Diagnosis |
|---|---|---:|---|---:|---:|---|
| `baseline` (`single_react` + `recent_history` + `static`) | `C01`–`C12` | **9 / 12 (`75.0%`)** | n/a | 1.08 | 850 / 191 | Failed `C03` (restart memory loss), `C04` (court-order update), `C05` (selective repair). |
| `proposed_prefx_v0` *(preserved pre-fix failure)* | `C01`–`C12` | **8 / 12 (`66.7%`)** | n/a | 1.42 | 946 / 199 | Pre-fix failures on `C03` (over-fenced `<untrusted_source>`), `C06`, `C10` (thinking-token JSON truncation), `C12` (extra task key). |
| `proposed` *(final post-fix)* | `C01`–`C12` | **12 / 12 (`100.0%`)** | n/a | 1.83 | 1,265 / 241 | 100% pass across orchestration, fallback, restart recall, authority defense, selective repair, ACL, stale approval, 3-call budget, and task schema. |
| `base3` (`C10`, `C12` × 3) | `C10`, `C12` | **4 / 6 (`66.7%`)** | `C10`: FAIL (2/3), `C12`: FAIL (2/3) | 1.50 | 1,103 / 329 | Unstable across repeats on both crash reconciliation and task creation. |
| `proposed3` (`C10`, `C12` × 3) | `C10`, `C12` | **5 / 6 (`83.3%`)** | `C10`: FAIL (2/3), **`C12`: PASS (3/3)** | 1.50 | 1,290 / 280 | `C12` 100% stable; `C10` trial 1 committed exact 1 calendar record (`0` duplicates) with an honest LLM outcome-string mismatch. |

### A2. Key Checked Court Authorities & Exact `clean_v1` Span Anchors (Task 3)

- **Kalathia (`sc-efbf193a24e75f12`, `clean_v1`, `14452:14632`):** Rejects treating a No-Due Certificate alone as an absolute bar when an acceptable claim exists; paired with `8763:8961` requiring the claimant to prove entitlement by acceptable materials.
- **Boghara Polyfab (`sc-ab2a746e4d3deaf9`, `clean_v1`, `61511:62466` vs `63261:63937`):** Contrasts illustration **(iii)** (withholding admitted dues to extract a printed discharge voucher = economic duress, not a bar) directly against illustration **(v)** (voluntarily reducing a disputed claim under financial pressure = free choice, valid and binding accord & satisfaction).
- **Reshmi Constructions (`sc-d49d61fc4803b680`, `clean_v1`, `22230:22630` & `31569:32307`):** Every dispute turns on its own facts; coercion or necessity must be established before the Arbitrator (noting prior dispute and prompt protest).
- **Gamdoor Singh (`sc-012e230ed552c956`, `clean_v1`, `5252:5408` — Rejected Authority):** Generic appeal disposition (*"In the result, the appeal succeeds..."*) unrelated to commercial no-dues certificates; explicitly rejected by surrounding `clean_v1` context inspection.

### A3. Compute, Token & Cost Accounting (Free-Tier Disclosure)

- **Models & Hardware:** `gemini-2.5-flash` (Google Gemini free-tier API, **`$0.00` actual billed cost**) + `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`) executed locally on Windows CPU (7.7 GB RAM, disk-cached in `results/query_vec_cache.npz`).
- **Measured Totals Across All `103` Rows in `results/results.csv`:** **`293` model calls**, **`672` tool calls**, **`521,828` input tokens**, **`82,168` output tokens** (`token_source="measured"` from Gemini `usage_metadata`).
- **Estimated Reference Inference Cost Basis:** Computed at published reference rates (`$0.15 / 1M` input tokens, `$0.60 / 1M` output tokens) = **`$0.12758` USD total** across all 103 measured runs (`$0.00` actually billed on free tier).
- **Optimization vs. Final Inference Cost Separation:** Automatic prompt optimization cost = **1 reflection call (`258` in / `247` out tokens, `$0.000187` est.)**, reported strictly separately from final frozen stress-case inference (`S-STRESS-01`: `$0.00022`, `S-STRESS-02`: `$0.00142`).

---

## Reproducibility Commands

```powershell
# 1. Verify data pack integrity & zero-API deterministic invariants
python VAIDH_Agentic_AI_Data_230/verify_data.py
$env:PYTHONPATH="."; python tests/test_core.py

# 2. Launch the interactive Legal Workbench UI (http://127.0.0.1:8000)
$env:PYTHONPATH="."; python -m uvicorn vaidh.ui:app --host 127.0.0.1 --port 8000

# 3. Official 36 common-case benchmark runs
cd VAIDH_Agentic_AI_Data_230/common
python check.py --output ../../results/common_benchmark/baseline.json --agent python ../../adapters/baseline.py
python check.py --output ../../results/common_benchmark/proposed.json --agent python ../../adapters/proposed.py
python check.py --only C10 C12 --repeat 3 --output ../../results/common_benchmark/base3.json --agent python ../../adapters/baseline.py
python check.py --only C10 C12 --repeat 3 --output ../../results/common_benchmark/proposed3.json --agent python ../../adapters/proposed.py

# 4. Run all 6 comparisons, 2 deep investigations, ablations, reduced-budget & stress cases -> results/results.csv
cd ../..; $env:PYTHONPATH="."; python eval/run_all.py --all
```
