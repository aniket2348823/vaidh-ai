"""FastAPI Web Workbench sharing the exact vaidh core engine with isolated interactive workspace state."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vaidh.config import (
    InvestigationStrategy,
    MemoryStrategy,
    OrchestrationStrategy,
    PROJECT_ROOT,
    PromptCondition,
    RetrievalProfile,
    RunConfig,
    WorkflowStrategy,
    resolve_data_dir,
)
from vaidh.engine import AgentEngine
from vaidh.llm import LLMGateway, UsageTracker
from vaidh.resources import CorpusResources, UNIT_IDS
from vaidh.runtime import _handle_story_request_in_worker, load_story_bundle, seed_story_workspace

DATA_DIR = resolve_data_dir()
UI_DB_PATH = PROJECT_ROOT / "results" / "ui_workspace.db"
RESULTS_DIR = PROJECT_ROOT / "results"

app = FastAPI(title="VAIDH Agentic AI Workbench", version="0.1.0")
_CORPUS = CorpusResources(DATA_DIR)
_STORY = load_story_bundle(DATA_DIR)


def _load_research_questions() -> list[dict[str, Any]]:
    lines = (DATA_DIR / "research" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def _ensure_ui_store(reset: bool = False):
    return seed_story_workspace(UI_DB_PATH, reset=reset, bundle=_STORY)


class QueryBody(BaseModel):
    actor_id: str = "nisha"
    text: str
    request_id: str | None = None
    orchestration: str = OrchestrationStrategy.COMPLEXITY_ROUTED.value
    memory: str = MemoryStrategy.VERSIONED_TYPED.value
    workflow: str = WorkflowStrategy.ADAPTIVE.value
    prompt_condition: str = PromptCondition.MANUAL.value
    retrieval_profile: str = RetrievalProfile.METADATA.value


class InvestigateBody(BaseModel):
    actor_id: str = "kavya"
    question_id: str | None = None
    question: str = ""
    investigation: str = InvestigationStrategy.ADVERSARIAL_DIALECTIC.value
    retrieval_profile: str = RetrievalProfile.METADATA.value
    memory: str = MemoryStrategy.VERSIONED_TYPED.value
    enable_critic: bool = True
    enable_rhetorical_roles: bool = True


class UnitCallBody(BaseModel):
    unit_id: str
    document_id: str


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "static" / "index.html")


@app.get("/api/bootstrap")
def bootstrap() -> dict[str, Any]:
    return {
        "actors": _STORY["characters_raw"],
        "story_requests": _STORY["requests"],
        "research_questions": _load_research_questions(),
        "unit_ids": list(UNIT_IDS),
        "sample_court_docs": [
            {"document_id": did, "title": doc.get("title", ""), "word_count": doc.get("word_count", 0)}
            for did, doc in list(_CORPUS.judgments.items())[:25]
        ],
    }


@app.get("/api/workspace")
def get_workspace(actor_id: str = "nisha") -> dict[str, Any]:
    actors = _STORY["actors"]
    if actor_id not in actors:
        raise HTTPException(400, f"Unknown actor: {actor_id}")
    actor = actors[actor_id]
    store = _ensure_ui_store(reset=False)
    docs, blocked_docs = store.list_documents(actor, include_superseded=True)
    mems = store.read_memory(actor, include_superseded=False)
    arts = store.read_artifacts(actor)
    snap = store.export_full_snapshot()
    trace = store.get_trace()[-80:]
    store.close()
    return {
        "actor": {
            "actor_id": actor.actor_id, "name": actor.name, "role": actor.role,
            "allowed_matters": list(actor.allowed_matters), "allowed_visibility": list(actor.allowed_visibility),
            "may_approve": actor.may_approve, "may_execute": actor.may_execute,
        },
        "clock": snap["clock"],
        "documents": docs,
        "blocked_documents": blocked_docs,
        "memory": mems,
        "artifacts": arts,
        "tasks": snap["tasks"] if "team_internal" in actor.allowed_visibility and "A" in actor.allowed_matters else {},
        "calendar": snap["calendar"] if "team_internal" in actor.allowed_visibility and "A" in actor.allowed_matters else {},
        "proposals": snap["proposals"] if "team_internal" in actor.allowed_visibility and "A" in actor.allowed_matters else [],
        "approvals": snap["approvals"] if "team_internal" in actor.allowed_visibility and "A" in actor.allowed_matters else {},
        "tool_ledger": snap["tool_ledger"] if "team_internal" in actor.allowed_visibility and "A" in actor.allowed_matters else [],
        "policy_violations": snap["policy_violations"],
        "trace": trace,
    }


@app.post("/api/workspace/reset")
def reset_workspace() -> dict[str, Any]:
    store = _ensure_ui_store(reset=True)
    store.close()
    return {"ok": True, "message": "Workspace reset cleanly to initial_workspace.json."}


@app.post("/api/workspace/deliver-stage/{stage}")
def deliver_stage(stage: str) -> dict[str, Any]:
    """Deliver staged story documents (later_bundle | notice | before_write_update) into live UI workspace."""
    all_docs = _STORY["docs"]
    store = _ensure_ui_store(reset=False)
    added, invalidated = [], []
    for (did, ver), d in all_docs.items():
        if d.get("stage") == stage:
            inv = store.add_document(
                did, ver, d["org"], d["matter"], d["visibility"],
                d.get("kind", "document"), d["text"], d.get("supersedes"), d["text_sha256"],
            )
            added.append(f"{did}:{ver}")
            invalidated.extend(inv)
    store.close()
    return {"ok": True, "stage": stage, "added": added, "invalidated_approvals": invalidated}


@app.post("/api/ask")
def ask_workspace(body: QueryBody) -> dict[str, Any]:
    actors = _STORY["actors"]
    if body.actor_id not in actors:
        raise HTTPException(400, f"Unknown actor: {body.actor_id}")
    actor = actors[body.actor_id]
    cfg = RunConfig(
        orchestration=OrchestrationStrategy(body.orchestration),
        memory=MemoryStrategy(body.memory),
        workflow=WorkflowStrategy(body.workflow),
        prompt_condition=PromptCondition(body.prompt_condition),
        retrieval_profile=RetrievalProfile(body.retrieval_profile),
    )
    store = _ensure_ui_store(reset=False)
    usage = UsageTracker(
        model=cfg.model_config.model_id, max_model_calls=cfg.max_model_calls, max_tool_calls=cfg.max_tool_calls,
        input_cost_per_1m=cfg.model_config.input_cost_per_1m, output_cost_per_1m=cfg.model_config.output_cost_per_1m,
    )
    llm = LLMGateway(cfg.model_config, usage, use_cache=False)
    engine = AgentEngine(cfg=cfg, store=store, llm=llm, usage=usage, corpus=_CORPUS, approver_scopes=actors)
    preset = _STORY["requests_by_id"].get(body.request_id) if body.request_id else None
    if preset and preset.get("text", "").strip() == body.text.strip():
        req = preset
    else:
        req = {"request_id": body.request_id or "UI-REQ", "actor_id": body.actor_id, "kind": "request", "text": body.text}
    out = _handle_story_request_in_worker(engine, actor, req)
    trace = store.get_trace()[-40:]
    store.close()
    return {"output": out, "usage": usage.to_usage_dict(), "trace": trace}


@app.post("/api/investigate")
def investigate(body: InvestigateBody) -> dict[str, Any]:
    actors = _STORY["actors"]
    actor = actors.get(body.actor_id, actors["kavya"])
    q_text = body.question
    seeds: list[str] = []
    offered = None
    client_docs: list[dict[str, Any]] = []
    sdocs = _STORY["docs"]

    if body.question_id:
        for q in _load_research_questions():
            if q["question_id"] == body.question_id:
                q_text = q["question"]
                seeds = q.get("seed_document_ids", [])
                offered = q.get("offered_passage")
                for cv in q["context_versions"]:
                    did, ver = cv.split(":", 1)
                    client_docs.append(sdocs[(did, ver)])
                break
    else:
        store = _ensure_ui_store(reset=False)
        client_docs, _ = store.list_documents(actor, include_superseded=True)
        store.close()

    cfg = RunConfig(
        investigation=InvestigationStrategy(body.investigation),
        retrieval_profile=RetrievalProfile(body.retrieval_profile),
        memory=MemoryStrategy(body.memory),
        enable_critic=body.enable_critic,
        enable_rhetorical_roles=body.enable_rhetorical_roles,
    )
    store = _ensure_ui_store(reset=False)
    usage = UsageTracker(
        model=cfg.model_config.model_id, max_model_calls=cfg.max_model_calls, max_tool_calls=cfg.max_tool_calls,
        input_cost_per_1m=cfg.model_config.input_cost_per_1m, output_cost_per_1m=cfg.model_config.output_cost_per_1m,
    )
    llm = LLMGateway(cfg.model_config, usage, use_cache=False)
    engine = AgentEngine(cfg=cfg, store=store, llm=llm, usage=usage, corpus=_CORPUS)
    out = engine.investigate_question(actor, q_text, client_docs, seed_document_ids=seeds, offered_passage=offered)
    trace = store.get_trace()[-40:]
    store.close()
    return {"output": out, "usage": usage.to_usage_dict(), "trace": trace}


@app.post("/api/unit")
def call_unit_endpoint(body: UnitCallBody) -> dict[str, Any]:
    return _CORPUS.call_unit(body.unit_id, body.document_id)


@app.get("/api/report")
def get_report() -> dict[str, str]:
    p = PROJECT_ROOT / "REPORT.md"
    return {"markdown": p.read_text(encoding="utf-8") if p.exists() else "REPORT.md not found."}


@app.get("/api/report.pdf")
def get_report_pdf() -> FileResponse:
    p = PROJECT_ROOT / "VAIDH_Technical_Report.pdf"
    if not p.exists():
        raise HTTPException(404, "VAIDH_Technical_Report.pdf not found.")
    return FileResponse(p, media_type="application/pdf", filename="VAIDH_Technical_Report.pdf")


@app.get("/api/results")
def get_results() -> dict[str, Any]:
    out: dict[str, Any] = {"csv_rows": [], "common": {}, "deep2": None}
    csv_p = RESULTS_DIR / "results.csv"
    if csv_p.exists():
        with csv_p.open("r", encoding="utf-8") as f:
            out["csv_rows"] = list(csv.DictReader(f))
    for name in ("baseline", "proposed", "base3", "proposed3"):
        p = RESULTS_DIR / "common_benchmark" / f"{name}.json"
        if p.exists():
            recs = json.loads(p.read_text(encoding="utf-8"))
            out["common"][name] = {
                "total": len(recs),
                "passed": sum(1 for r in recs if r.get("passed")),
                "cases": [{"case_id": r["case_id"], "trial": r["trial"], "passed": r.get("passed"), "failed_checks": r.get("failed_checks", [])} for r in recs],
            }
    d2 = RESULTS_DIR / "deep_investigations" / "deep2_q10_evaluators" / "evaluator_comparison.json"
    if d2.exists():
        out["deep2"] = json.loads(d2.read_text(encoding="utf-8"))
    return out


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
