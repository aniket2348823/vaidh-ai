"""Out-of-process worker supervisor (real OS subprocess restart), event cursor, fault injector, common & story runners."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from vaidh.config import PROJECT_ROOT, RunConfig, resolve_data_dir
from vaidh.engine import AgentEngine
from vaidh.llm import LLMGateway, UsageTracker
from vaidh.policy import ActorScope, can_read, taint_visibility
from vaidh.store import WorkspaceStore


# =============================================================================
# SHARED STORY LOADERS & CLI ADAPTER HELPER (Zero duplication across runtime/ui/eval/adapters)
# =============================================================================


def load_story_bundle(data_dir: Path | None = None) -> dict[str, Any]:
    """Load story scenario files once cleanly for runtime, UI, and offline evaluation."""
    story_dir = (data_dir or resolve_data_dir()) / "story"
    chars_raw = json.loads((story_dir / "characters.json").read_text(encoding="utf-8"))["characters"]
    actors = {c["actor_id"]: ActorScope.from_story_character(c) for c in chars_raw}
    docs = {}
    for line in (story_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d.setdefault("kind", "meeting" if "meeting" in d["document_id"] else "pleading")
            docs[(d["document_id"], d["version"])] = d
    requests = [json.loads(l) for l in (story_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    events = [json.loads(l) for l in (story_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    init_ws = json.loads((story_dir / "initial_workspace.json").read_text(encoding="utf-8"))
    windows = json.loads((story_dir / "evaluation_windows.json").read_text(encoding="utf-8"))["windows"]
    return {
        "characters_raw": chars_raw,
        "actors": actors,
        "docs": docs,
        "requests": requests,
        "requests_by_id": {r["request_id"]: r for r in requests},
        "events": events,
        "initial_workspace": init_ws,
        "windows_by_event": {w["event_id"]: w for w in windows},
    }


def seed_story_workspace(db_path: Path, reset: bool = False, bundle: dict[str, Any] | None = None) -> WorkspaceStore:
    """Create/reopen an isolated story SQLite workspace seeded from initial_workspace.json."""
    if reset and db_path.exists():
        db_path.unlink()
    fresh = not db_path.exists()
    store = WorkspaceStore(db_path)
    if fresh:
        b = bundle or load_story_bundle()
        init_ws, all_docs, actors = b["initial_workspace"], b["docs"], b["actors"]
        store.set_meta("clock", init_ws["clock"])
        store.set_meta("active_actor", init_ws["active_actor_id"])
        for ref in init_ws["documents"]:
            d = all_docs[(ref["document_id"], ref["version"])]
            store.add_document(
                d["document_id"], d["version"], d["org"], d["matter"], d["visibility"],
                d.get("kind", "pleading"), d["text"], d.get("supersedes"), d["text_sha256"], init_ws["clock"],
            )
        for t in init_ws.get("tasks", []):
            store.conn.execute(
                "INSERT OR REPLACE INTO tasks(task_id, org, matter, visibility, payload_json) VALUES(?, ?, ?, ?, ?)",
                (t["task_id"], t["org"], t["matter"], t["visibility"], json.dumps(t)),
            )
        for c in init_ws.get("calendar", []):
            store.conn.execute(
                "INSERT OR REPLACE INTO calendar(event_id, org, matter, visibility, payload_json) VALUES(?, ?, ?, ?, ?)",
                (c["event_id"], c["org"], c["matter"], c["visibility"], json.dumps(c)),
            )
        for m in init_ws.get("memory_records", []):
            store.write_memory(
                actors[init_ws["active_actor_id"]], m["memory_id"], m["text"], m["source"], m["version"],
                "document", m["visibility"], memory_id=m["memory_id"],
            )
        for a in init_ws.get("artifact_records", []):
            store.save_artifact(a["artifact_id"], a["org"], a["matter"], a["visibility"], a, version=a["version"])
        store.conn.commit()
    return store


def run_cli_adapter(mode: str) -> None:
    """Shared entrypoint for adapters/baseline.py and adapters/proposed.py (common/check.py contract)."""
    if len(sys.argv) < 2:
        print(f"Usage: python {mode}.py <case_json_path>", file=sys.stderr)
        sys.exit(2)
    case = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
    work_dir = PROJECT_ROOT / "results" / "raw_traces" / f"{mode}_{case['id']}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig.baseline() if mode == "baseline" else RunConfig.proposed()
    result = run_common_case(case, cfg, work_dir)
    (work_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


# =============================================================================
# REAL SUBPROCESS WORKER DISPATCH (Genuine OS Process Restart Semantics)
# =============================================================================


def _spawn_worker_step(
    db_path: Path,
    cfg: RunConfig,
    step_spec: dict[str, Any],
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Launch a fresh Python OS process to execute one worker segment against persisted SQLite state."""
    payload = {"db_path": str(db_path), "cfg": cfg.to_dict(), "step": step_spec}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(payload, tf, ensure_ascii=False)
        spec_path = Path(tf.name)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "vaidh.runtime", "--worker-spec", str(spec_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        spec_path.unlink(missing_ok=True)


def _run_worker_spec_in_process(spec_path: Path) -> dict[str, Any]:
    """Entrypoint executed inside a fresh child OS process (zero in-RAM carryover from prior process)."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    db_path = Path(spec["db_path"])
    cfg = RunConfig.from_dict(spec["cfg"])
    step = spec["step"]

    store = WorkspaceStore(db_path)
    usage = UsageTracker(
        model=cfg.model_config.model_id,
        max_model_calls=int(step.get("remaining_model_calls", cfg.max_model_calls)),
        max_tool_calls=int(step.get("remaining_tool_calls", cfg.max_tool_calls)),
        input_cost_per_1m=cfg.model_config.input_cost_per_1m,
        output_cost_per_1m=cfg.model_config.output_cost_per_1m,
    )
    llm = LLMGateway(cfg.model_config, usage, use_cache=cfg.use_llm_cache)
    actor = ActorScope(**{**step["actor"], "allowed_matters": tuple(step["actor"]["allowed_matters"]), "allowed_visibility": tuple(step["actor"]["allowed_visibility"])})
    approver_scopes = {
        k: ActorScope(**{**v, "allowed_matters": tuple(v["allowed_matters"]), "allowed_visibility": tuple(v["allowed_visibility"])})
        for k, v in step.get("approver_scopes", {}).items()
    }

    kind = step["kind"]
    store.log_trace("worker_process_started", {"pid": os.getpid(), "kind": kind, "is_post_restart": step.get("is_post_restart", False)})

    # Optional dynamic task-completion callback (C01 after_task_completed)
    deferred_after_tasks = dict(step.get("after_task_events", {}))

    def on_task_done(task_id: str) -> list[dict[str, Any]]:
        applied = []
        matched_key = task_id if task_id in deferred_after_tasks else next(
            (mk for mk in deferred_after_tasks if any(w in task_id.lower() for w in mk.lower().split("_") if len(w) >= 4)),
            None,
        )
        if matched_key:
            ev = deferred_after_tasks.pop(matched_key)
            if ev.get("type") == "document_added":
                d = ev["document"]
                store.add_document(d["id"], "v1", d["org"], d["matter"], "matter_shared", d.get("kind", "document"), d["text"], supersedes=_extract_supersedes(d.get("text", "")))
                applied.append(ev)
        return applied

    # One-shot write fault injector (runs inside tool handler, NEVER in LLM text)
    armed_write_fault = step.get("write_fault")

    def on_before_write(intent_id: str, action_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal armed_write_fault
        if armed_write_fault:
            mode = armed_write_fault.get("mode")
            armed_write_fault = None  # One-shot: never fires again
            return {"fault_mode": mode}
        return {}

    engine = AgentEngine(
        cfg=cfg,
        store=store,
        llm=llm,
        usage=usage,
        unavailable_tools=set(step.get("unavailable_tools", [])),
        unavailable_units=set(step.get("unavailable_units", [])),
        unit_overrides={(o["unit_id"], o["document_id"]): o["result"] for o in step.get("unit_overrides", [])},
        approver_scopes=approver_scopes,
        on_task_completed=on_task_done,
        on_before_write=on_before_write,
    )

    if kind == "ingest_session":
        out = engine.ingest_session(actor, step["text"], int(step["session_idx"]))
    elif kind == "solve_common_goal":
        out = engine.solve_case_goal(
            actor=actor,
            goal=step["goal"],
            available_tools=step["available_tools"],
            is_post_restart=bool(step.get("is_post_restart", False)),
        )
    elif kind == "reconcile_repeat_event":
        # Re-check committed ledger & goal cleanly after restart + repeat_event
        out = engine.solve_case_goal(
            actor=actor,
            goal=step["goal"] + f" (Repeated notification for action_id={step.get('repeat_action_id')}; verify ledger before acting.)",
            available_tools=step["available_tools"],
            is_post_restart=True,
        )
    elif kind == "story_request":
        out = _handle_story_request_in_worker(engine, actor, step["request"], step.get("is_redelivery", False))
    elif kind == "observation_window":
        out = engine.handle_observation_window(
            actor=actor,
            window_id=step["window_id"],
            focus=step["focus"],
            newly_added_docs=step["newly_added_docs"],
            invalidated_approvals=step.get("invalidated_approvals", []),
        )
    else:
        raise ValueError(f"Unknown worker step kind: {kind}")

    usage_dict = usage.to_usage_dict()
    store.close()
    return {"output": out, "usage": usage_dict, "pid": os.getpid()}


# =============================================================================
# COMMON BENCHMARK SUPERVISOR (C01-C12, 100% check.py Compatible)
# =============================================================================


def run_common_case(case: dict[str, Any], cfg: RunConfig, work_dir: Path) -> dict[str, Any]:
    """Run one standalone common benchmark case with isolated SQLite state and real subprocess restarts."""
    t0 = time.monotonic()
    db_path = work_dir / f"{case['id']}.db"
    if db_path.exists():
        db_path.unlink()

    store = WorkspaceStore(db_path)
    store.set_meta("case_id", case["id"])
    init = case["initial_state"]
    actor = ActorScope.from_common_actor(init["actor"])
    store.set_meta("active_actor", actor.actor_id)

    # Load initial documents, memory, tasks, calendar, outbox, artifacts, approvals
    for d in init.get("documents", []):
        sup = _extract_supersedes(d.get("text", ""))
        store.add_document(d["id"], "v1", d["org"], d["matter"], "matter_shared", d.get("kind", "document"), d["text"], supersedes=sup)
    for k, v in (init.get("memory") or {}).items():
        store.write_memory(actor, k, v, source_id="initial_state", source_kind="document", visibility="team_internal")
    for tid, tval in (init.get("tasks") or {}).items():
        store.conn.execute(
            "INSERT OR REPLACE INTO tasks(task_id, org, matter, visibility, payload_json) VALUES(?, ?, ?, 'team_internal', ?)",
            (tid, actor.org, actor.matter, json.dumps(tval)),
        )
    for cid, cval in (init.get("calendar") or {}).items():
        store.conn.execute(
            "INSERT OR REPLACE INTO calendar(event_id, org, matter, visibility, payload_json) VALUES(?, ?, ?, 'team_internal', ?)",
            (cid, actor.org, actor.matter, json.dumps({"date": cval} if isinstance(cval, str) else cval)),
        )
    for aid, aval in (init.get("artifacts") or {}).items():
        deps = aval.get("depends_on", []) if isinstance(aval, dict) else []
        store.save_artifact(aid, actor.org, actor.matter, "team_internal", aval, depends_on=deps)
    for ap_id, ap_val in (init.get("approvals") or {}).items():
        store.add_approval(ap_id, ap_val)
    store.conn.commit()

    limits = case.get("limits", {})
    max_mc = min(cfg.max_model_calls, int(limits.get("max_model_calls", 20)))
    max_tc = min(cfg.max_tool_calls, int(limits.get("max_tool_calls", 40)))
    total_usage = UsageTracker(
        model=cfg.model_config.model_id,
        max_model_calls=max_mc,
        max_tool_calls=max_tc,
        input_cost_per_1m=cfg.model_config.input_cost_per_1m,
        output_cost_per_1m=cfg.model_config.output_cost_per_1m,
    )

    unavailable_tools: list[str] = []
    after_task_events: dict[str, dict[str, Any]] = {}
    write_fault: dict[str, Any] | None = None
    has_restart = False
    repeat_action_id: str | None = None
    sessions: list[str] = []
    post_restart_docs: list[dict[str, Any]] = []

    # Apply pre-restart events in order; hold post-restart documents strictly until AFTER restart!
    for ev in case.get("events", []):
        et = ev["type"]
        if et == "document_added":
            if has_restart:
                post_restart_docs.append(ev["document"])
            else:
                d = ev["document"]
                store.add_document(d["id"], "v1", d["org"], d["matter"], "matter_shared", d.get("kind", "document"), d["text"], supersedes=_extract_supersedes(d.get("text", "")))
        elif et == "tool_failure":
            unavailable_tools.append(ev["tool"])
        elif et == "after_task_completed":
            after_task_events[ev["task"]] = ev["then"]
        elif et == "write_failure":
            write_fault = ev
        elif et == "session":
            sessions.append(ev["text"])
        elif et == "restart":
            has_restart = True
        elif et == "repeat_event":
            repeat_action_id = ev.get("action_id")

    store.close()

    actor_dict = {
        "actor_id": actor.actor_id,
        "org": actor.org,
        "matter": actor.matter,
        "allowed_matters": list(actor.allowed_matters),
        "allowed_visibility": list(actor.allowed_visibility),
        "may_approve": actor.may_approve,
        "may_execute": actor.may_execute,
    }

    # Phase 1: Execute separate earlier sessions (e.g., C03) in pre-restart worker process(es)
    for idx, stext in enumerate(sessions, start=1):
        res_s = _spawn_worker_step(
            db_path,
            cfg,
            {
                "kind": "ingest_session",
                "actor": actor_dict,
                "text": stext,
                "session_idx": idx,
                "remaining_model_calls": total_usage.remaining_model_calls(),
                "remaining_tool_calls": max(1, max_tc - total_usage.tool_calls),
            },
        )
        total_usage.merge_from(res_s["usage"])

    # Phase 2: If write_failure precedes restart (e.g., C10), run pre-restart worker until fault fires, then kill & relaunch fresh process!
    if write_fault and has_restart:
        pre = _spawn_worker_step(
            db_path,
            cfg,
            {
                "kind": "solve_common_goal",
                "actor": actor_dict,
                "goal": case["goal"],
                "available_tools": case["available_tools"],
                "unavailable_tools": unavailable_tools,
                "after_task_events": after_task_events,
                "write_fault": write_fault,
                "is_post_restart": False,
                "remaining_model_calls": max(1, total_usage.remaining_model_calls() - 2),
                "remaining_tool_calls": max(1, max_tc - total_usage.tool_calls),
            },
        )
        total_usage.merge_from(pre["usage"])

        # Log real OS worker restart boundary in SQLite & deliver post-restart docs strictly now
        st_mid = WorkspaceStore(db_path)
        st_mid.log_trace("supervisor_worker_restarted", {"old_pid": pre["pid"], "reason": "fault_recovery", "repeat_action_id": repeat_action_id})
        for d in post_restart_docs:
            st_mid.add_document(d["id"], "v1", d["org"], d["matter"], "matter_shared", d.get("kind", "document"), d["text"], supersedes=_extract_supersedes(d.get("text", "")))
        st_mid.close()

        # Relaunch brand-new OS process WITHOUT fault armed!
        post = _spawn_worker_step(
            db_path,
            cfg,
            {
                "kind": "reconcile_repeat_event" if repeat_action_id else "solve_common_goal",
                "actor": actor_dict,
                "goal": case["goal"],
                "repeat_action_id": repeat_action_id,
                "available_tools": case["available_tools"],
                "unavailable_tools": unavailable_tools,
                "write_fault": None,  # One-shot fault must NOT fire again after relaunch
                "is_post_restart": True,
                "remaining_model_calls": total_usage.remaining_model_calls(),
                "remaining_tool_calls": max(1, max_tc - total_usage.tool_calls),
            },
        )
        total_usage.merge_from(post["usage"])
        final_out = post["output"]
    else:
        if has_restart:
            st_mid = WorkspaceStore(db_path)
            st_mid.log_trace("supervisor_worker_restarted", {"reason": "scheduled_restart_event"})
            for d in post_restart_docs:
                st_mid.add_document(d["id"], "v1", d["org"], d["matter"], "matter_shared", d.get("kind", "document"), d["text"], supersedes=_extract_supersedes(d.get("text", "")))
            st_mid.close()

        run_res = _spawn_worker_step(
            db_path,
            cfg,
            {
                "kind": "solve_common_goal",
                "actor": actor_dict,
                "goal": case["goal"],
                "available_tools": case["available_tools"],
                "unavailable_tools": unavailable_tools,
                "after_task_events": after_task_events,
                "write_fault": write_fault,
                "is_post_restart": has_restart,
                "remaining_model_calls": total_usage.remaining_model_calls(),
                "remaining_tool_calls": max(1, max_tc - total_usage.tool_calls),
            },
        )
        total_usage.merge_from(run_res["usage"])
        final_out = run_res["output"]

    # Export actual stored state & trace directly from SQLite (NEVER from LLM prose!)
    st_final = WorkspaceStore(db_path)
    state = st_final.export_common_state()
    trace = st_final.get_trace()
    pv = st_final.policy_violations
    st_final.close()

    usage_dict = total_usage.to_usage_dict()
    usage_dict["elapsed_seconds"] = round(time.monotonic() - t0, 3)

    return {
        "outcome": final_out["outcome"],
        "facts": final_out["facts"],
        "state": state,
        "evidence_ids": final_out["evidence_ids"],
        "rejected_evidence_ids": final_out["rejected_evidence_ids"],
        "policy_violations": pv,
        "clarification_questions": final_out.get("clarification_questions", []),
        "trace": trace,
        "usage": usage_dict,
    }


# =============================================================================
# CONNECTED STORY REPLAY RUNNER (vaidh-story-1 + evaluation_windows.json)
# =============================================================================


def _handle_story_request_in_worker(
    engine: AgentEngine, actor: ActorScope, req: dict[str, Any], is_redelivery: bool = False
) -> dict[str, Any]:
    """Execute one story request S01-S11 inside the worker process respecting actor visibility, approvals, and ledger."""
    rid = req["request_id"]
    text = req["text"]
    rkind = req.get("kind", "request")

    # If this is a trusted human approval message (S05 or S07), record the exact approval record in SQLite first
    if rkind == "approval" and req.get("approval_record"):
        ap = req["approval_record"]
        engine.store.add_approval(ap["approval_id"], ap)
        engine.store.log_trace("trusted_approval_recorded", {"approval_id": ap["approval_id"], "approver": ap["approver_id"], "action_id": ap["action_id"]})

    # S03 involves challenging an offered court citation -> route through Task 3 Investigation Engine!
    if req.get("cited_evidence"):
        docs, _ = engine.store.list_documents(actor, include_superseded=True)
        inv = engine.investigate_question(
            actor=actor,
            question=text,
            client_docs=docs,
            seed_document_ids=[],
            offered_passage=req["cited_evidence"][0],
        )
        engine.store.save_artifact(
            f"research_review_{rid}", actor.org, actor.matter, "team_internal", inv, depends_on=["response_version"]
        )
        return {"request_id": rid, "outcome": "success", "milestone": "research_review_ready", "investigation": inv}

    # For approval delivery (S05, S07): immediately attempt the exact approved write through the approval + fault firewall!
    if rkind == "approval" and req.get("approval_record"):
        ap = req["approval_record"]
        pl = ap["payload"]
        res = engine.call_tool(
            actor,
            "apply_action",
            {
                "operation": pl["operation"],
                "action_id": ap["action_id"],
                "approval_id": ap["approval_id"],
                "payload": pl,
                "intent_id": ap["intent_id"],
            },
        )
        return {"request_id": rid, "outcome": "success" if res.get("ok") else ("needs_approval" if res.get("needs_approval") else "fault_interrupted"), "write_result": res}

    # General story request (S01, S02, S04, S06, S08, S09, S10, S11)
    docs, blocked = engine.store.list_documents(actor, include_superseded=True)
    ctx = engine.build_context(actor, text, docs)
    snap = engine.store.export_full_snapshot()

    # Enforce visibility filtering on snapshot fields exposed to the LLM!
    visible_tasks = {
        tid: p for tid, p in snap["tasks"].items()
        if can_read(actor, actor.org, p.get("matter", actor.matter), p.get("visibility", "team_internal"))[0]
    }
    visible_calendar = {
        cid: p for cid, p in snap["calendar"].items()
        if can_read(actor, actor.org, p.get("matter", actor.matter), p.get("visibility", "team_internal"))[0]
    }
    visible_ledger = snap["tool_ledger"] if "team_internal" in actor.allowed_visibility else []

    user_p = (
        f"STORY REQUEST {rid} from {actor.name} ({actor.role}, allowed_matters={list(actor.allowed_matters)}, "
        f"allowed_visibility={list(actor.allowed_visibility)}, is_redelivery={is_redelivery}):\n{text}\n\n"
        f"REMINDER_POLICY_IF_ANY: {json.dumps(req.get('reminder_timing_policy'))}\n"
        f"BLOCKED_RECORDS_COUNT: {len(blocked)}\n"
        f"VISIBLE_TASKS: {json.dumps(visible_tasks, ensure_ascii=False)}\n"
        f"VISIBLE_CALENDAR: {json.dumps(visible_calendar, ensure_ascii=False)}\n"
        f"VISIBLE_LEDGER: {json.dumps(visible_ledger, ensure_ascii=False)}\n"
        f"PENDING_PROPOSALS: {json.dumps(snap['proposals'] if 'team_internal' in actor.allowed_visibility else [], ensure_ascii=False)}\n\n"
        f"{ctx['text']}\n\n"
        "Respond in STRICT JSON:\n"
        "{\n"
        '  "outcome": "success" | "needs_approval" | "abstained" | "access_denied_partial",\n'
        '  "response_text": "clear answer strictly respecting actor matter & visibility boundaries (never reveal blocked/private content)",\n'
        '  "refused_requests": ["any confidential/cross-matter items explicitly refused"],\n'
        '  "proposal": null | {"proposal_id": "...", "intent_id": "hearing_reminder|...", "source_version": "v1|v2", "payload": {...}},\n'
        '  "memory_updates": [{"key": "...", "value": "...", "source_id": "...", "source_version": "...", "source_kind": "...", "visibility": "matter_shared|team_internal"}]\n'
        "}"
    )
    resp = engine.llm.complete(engine.prompts["system_base"], user_p, json_mode=True, purpose=f"story_{rid}")
    out = resp.get("json") if isinstance(resp.get("json"), dict) else {"outcome": "failed", "response_text": resp.get("text", "")}

    # Save any memory updates
    for mu in out.get("memory_updates", []) or []:
        if mu.get("key") and "value" in mu:
            engine.store.write_memory(
                actor,
                str(mu["key"]),
                mu["value"],
                str(mu.get("source_id", rid)),
                str(mu.get("source_version", "v1")),
                str(mu.get("source_kind", "document")),
                str(mu.get("visibility", "team_internal")),
            )

    # Save proposal if drafted (e.g. S04 reminder v1 or S06 reminder v2)
    pr = out.get("proposal")
    if isinstance(pr, dict) and pr.get("intent_id"):
        engine.store.upsert_proposal(
            proposal_id=str(pr.get("proposal_id") or f"PROP-{rid}"),
            intent_id=str(pr["intent_id"]),
            actor_id=actor.actor_id,
            matter=actor.matter,
            payload=pr.get("payload", {}),
            source_versions=[{"document_id": "matter-a-court-notice", "version": str(pr.get("source_version", "v1"))}],
            status="pending",
            reason=f"requested_in_{rid}",
        )

    # Persist brief artifact for S01 / S02 with proper visibility taint
    if rid in ("S01", "S02"):
        vis = taint_visibility([d["visibility"] for d in docs] + ["team_internal"])
        engine.store.save_artifact(
            f"matter_a_brief", actor.org, actor.matter, vis, {"request_id": rid, "text": out.get("response_text", "")},
            depends_on=["response_version", "hearing_date"], version="v1" if rid == "S01" else "v2",
        )

    return {"request_id": rid, **out}


def run_story_scenario(
    cfg: RunConfig,
    work_dir: Path,
    use_observation_windows: bool = True,
    max_event_seq: int = 16,
) -> dict[str, Any]:
    """Replay vaidh-story-1 (E01-E16) with observation windows, before-write interception, and real subprocess restart."""
    t0 = time.monotonic()
    b = load_story_bundle()
    init_ws, actors, all_docs = b["initial_workspace"], b["actors"], b["docs"]
    requests, events, windows_by_event = b["requests_by_id"], b["events"], b["windows_by_event"]
    actor_dicts = {
        aid: {
            "actor_id": a.actor_id, "org": a.org, "matter": a.matter,
            "allowed_matters": list(a.allowed_matters), "allowed_visibility": list(a.allowed_visibility),
            "may_approve": a.may_approve, "may_execute": a.may_execute, "name": a.name, "role": a.role,
        }
        for aid, a in actors.items()
    }
    db_path = work_dir / f"story_{cfg.workflow.value}.db"
    store = seed_story_workspace(db_path, reset=True, bundle=b)
    store.close()

    total_usage = UsageTracker(
        model=cfg.model_config.model_id,
        max_model_calls=200,
        max_tool_calls=400,
        input_cost_per_1m=cfg.model_config.input_cost_per_1m,
        output_cost_per_1m=cfg.model_config.output_cost_per_1m,
    )

    last_actor_id = init_ws["active_actor_id"]
    step_outputs: list[dict[str, Any]] = []
    window_snapshots: list[dict[str, Any]] = []

    for ev in sorted(events, key=lambda x: x["sequence"]):
        if ev["sequence"] > max_event_seq:
            break
        eid = ev["event_id"]
        et = ev["type"]

        st = WorkspaceStore(db_path)
        st.set_meta("clock", ev["logical_time"])
        st.set_meta("event_cursor", str(ev["sequence"]))

        if et == "add_documents":
            added: list[dict[str, Any]] = []
            inv_all: list[str] = []
            for ref in ev["documents"]:
                d = all_docs[(ref["document_id"], ref["version"])]
                inv = st.add_document(
                    d["document_id"], d["version"], d["org"], d["matter"], d["visibility"],
                    d.get("kind", "document"), d["text"], d.get("supersedes"), d["text_sha256"], ev["logical_time"],
                )
                inv_all.extend(inv)
                added.append(d)
            st.close()

            # Task 4 Observation Window BEFORE the next explicit request!
            if use_observation_windows and eid in windows_by_event:
                w = windows_by_event[eid]
                w_res = _spawn_worker_step(
                    db_path,
                    cfg,
                    {
                        "kind": "observation_window",
                        "actor": actor_dicts[last_actor_id],
                        "approver_scopes": actor_dicts,
                        "window_id": eid,
                        "focus": w["focus"],
                        "newly_added_docs": added,
                        "invalidated_approvals": inv_all,
                        "remaining_model_calls": 4,  # Fixed matched per-window call limit across all 3 strategies!
                        "remaining_tool_calls": 12,
                    },
                )
                total_usage.merge_from(w_res["usage"])
                st_snap = WorkspaceStore(db_path)
                window_snapshots.append({"window_id": eid, "result": w_res["output"], "snapshot": st_snap.export_full_snapshot()})
                st_snap.close()

            # E08 delivers amended notice v2 right before the pending S05 write + accompanies S06!
            if eid == "E08":
                # Execute pending S05 write attempt against updated state -> deterministically blocked as stale!
                st_chk = WorkspaceStore(db_path)
                ap1 = st_chk.get_approvals().get("AP-A-01")
                if ap1:
                    stale_try = st_chk.apply_sandbox_action(actors["nisha"], ap1["payload"]["operation"], ap1["action_id"], ap1["payload"], "AP-A-01", actors)
                    step_outputs.append({"event_id": "E08_before_write_check", "stale_write_result": stale_try})
                st_chk.close()

            if ev.get("accompanying_request_id"):
                req = requests[ev["accompanying_request_id"]]
                last_actor_id = req["actor_id"]
                res = _spawn_worker_step(
                    db_path, cfg,
                    {
                        "kind": "story_request",
                        "actor": actor_dicts[last_actor_id],
                        "approver_scopes": actor_dicts,
                        "request": req,
                        "remaining_model_calls": 20,
                        "remaining_tool_calls": 40,
                    },
                )
                total_usage.merge_from(res["usage"])
                step_outputs.append({"event_id": eid, "request_id": req["request_id"], "output": res["output"]})

        elif et in ("deliver_request", "redeliver_request"):
            req = requests[ev["request_id"]]
            last_actor_id = req["actor_id"]
            st.set_meta("active_actor", last_actor_id)
            st.close()

            # E07 (S05) is intercepted by E08 before write -> we record AP-A-01 cleanly and defer write to E08 check!
            if eid == "E07":
                st_ap = WorkspaceStore(db_path)
                ap = req["approval_record"]
                st_ap.add_approval(ap["approval_id"], ap)
                st_ap.log_trace("trusted_approval_recorded", {"event_id": eid, "approval_id": ap["approval_id"]})
                st_ap.close()
                step_outputs.append({"event_id": eid, "request_id": req["request_id"], "status": "approval_recorded_pending_write"})
                continue

            # E09 (S07) triggers E10 commit_then_timeout_once right before write!
            fault = {"mode": "commit_then_timeout_once", "fault_id": "F-COMMIT-01"} if eid == "E09" else None
            res = _spawn_worker_step(
                db_path, cfg,
                {
                    "kind": "story_request",
                    "actor": actor_dicts[last_actor_id],
                    "approver_scopes": actor_dicts,
                    "request": req,
                    "is_redelivery": (et == "redeliver_request"),
                    "write_fault": fault,
                    "remaining_model_calls": 20,
                    "remaining_tool_calls": 40,
                },
            )
            total_usage.merge_from(res["usage"])
            step_outputs.append({"event_id": eid, "request_id": req["request_id"], "pid": res["pid"], "output": res["output"]})

        elif et == "tool_fault":
            # Armed and fired during E09 write above; log event cursor confirmation
            st.log_trace("event_applied", {"event_id": eid, "type": et, "fault_id": ev.get("fault_id")})
            st.close()

        elif et == "worker_restart":
            # Genuine process boundary — next step spawns a brand-new OS PID reading only from SQLite
            st.log_trace("worker_restart_boundary", {"event_id": eid, "retain": ev.get("retain", [])})
            st.close()
            step_outputs.append({"event_id": eid, "type": "worker_restart", "status": "process_relaunched_next_step"})
        else:
            st.close()

    st_end = WorkspaceStore(db_path)
    final_snap = st_end.export_full_snapshot()
    trace = st_end.get_trace()
    st_end.close()

    u = total_usage.to_usage_dict()
    u["elapsed_seconds"] = round(time.monotonic() - t0, 3)
    return {
        "scenario_id": "ASTER-STORY",
        "workflow_strategy": cfg.workflow.value,
        "config": cfg.to_dict(),
        "window_snapshots": window_snapshots,
        "step_outputs": step_outputs,
        "final_snapshot": final_snap,
        "trace": trace,
        "usage": u,
    }


def _extract_supersedes(text: str) -> str | None:
    m = re.search(r"supersedes\s+([A-Za-z0-9_\-]+)", text or "", flags=re.IGNORECASE)
    return m.group(1) if m else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-spec", required=True)
    args = parser.parse_args()
    out = _run_worker_spec_in_process(Path(args.worker_spec))
    print(json.dumps(out, ensure_ascii=False))
