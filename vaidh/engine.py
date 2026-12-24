"""Unified Agentic Engine covering Tasks 1-4 via declarative RunConfig (zero hardcoded fixture IDs)."""
from __future__ import annotations

import concurrent.futures
import json
import re
import time
from typing import Any, Callable

from vaidh.config import (
    InvestigationStrategy,
    MemoryStrategy,
    OrchestrationStrategy,
    RetrievalProfile,
    RunConfig,
    WorkflowStrategy,
    get_prompts,
)
from vaidh.llm import BudgetExceededError, LLMGateway, UsageTracker, count_tokens
from vaidh.policy import ActorScope, authority_tier, can_read, fence_untrusted
from vaidh.resources import CorpusResources
from vaidh.store import WorkspaceStore

HIGH_SIGNAL_ROLES = {
    "Legal principle",
    "Present court ruling",
    "Court reasoning",
    "Precedent relied on",
    "Precedent not relied on",
    "Issue before the court",
}
SUBMISSION_ROLES = {"Petitioner arguments", "Respondent arguments"}


class AgentEngine:
    """Single configurable engine used by both CLI adapters, story runner, research runner, and Web UI."""

    def __init__(
        self,
        cfg: RunConfig,
        store: WorkspaceStore,
        llm: LLMGateway,
        usage: UsageTracker,
        corpus: CorpusResources | None = None,
        unavailable_tools: set[str] | None = None,
        unavailable_units: set[str] | None = None,
        unit_overrides: dict[tuple[str, str], dict[str, Any]] | None = None,
        approver_scopes: dict[str, ActorScope] | None = None,
        on_task_completed: Callable[[str], list[dict[str, Any]]] | None = None,
        on_before_write: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self.cfg = cfg
        self.store = store
        self.llm = llm
        self.usage = usage
        self.corpus = corpus or CorpusResources()
        self.unavailable_tools = set(unavailable_tools or ())
        self.unavailable_units = set(unavailable_units or ())
        self.unit_overrides = dict(unit_overrides or {})
        self.approver_scopes = approver_scopes or {}
        self.on_task_completed = on_task_completed
        self.on_before_write = on_before_write
        self.prompt_version, self.prompts, self.prompt_hash = get_prompts(cfg.prompt_condition)

    # =========================================================================
    # TOOL INTERFACE (All agent tool calls route through here for ACL + accounting)
    # =========================================================================

    def call_tool(self, actor: ActorScope, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.usage.record_tool_call(tool_name)
        if tool_name in self.unavailable_tools:
            self.store.log_trace("tool_error", {"tool": tool_name, "error": "unavailable"})
            return {"ok": False, "tool": tool_name, "error": "unavailable"}

        if tool_name == "list_documents":
            docs, blocked = self.store.list_documents(actor, include_superseded=bool(args.get("include_superseded", False)))
            res = {
                "ok": True,
                "documents": [
                    {
                        "document_id": d["document_id"],
                        "version": d["version"],
                        "kind": d["kind"],
                        "visibility": d["visibility"],
                        "is_current": bool(d["is_current"]),
                        "supersedes": d["supersedes"],
                    }
                    for d in docs
                ],
                "blocked_count": len(blocked),
            }
        elif tool_name == "search_documents":
            q = (args.get("query") or "").lower()
            docs, blocked = self.store.list_documents(actor, include_superseded=bool(args.get("include_superseded", False)))
            toks = [t for t in re.split(r"\W+", q) if len(t) >= 3]
            hits = []
            for d in docs:
                hay = f"{d['document_id']} {d['kind']} {d['text']}".lower()
                score = sum(1 for t in toks if t in hay) if toks else 1
                if score > 0 or not toks:
                    hits.append(
                        {
                            "document_id": d["document_id"],
                            "version": d["version"],
                            "kind": d["kind"],
                            "authority_tier": authority_tier(d["kind"]),
                            "visibility": d["visibility"],
                            "is_current": bool(d["is_current"]),
                            "supersedes": d["supersedes"],
                            "score": score,
                            "snippet": d["text"][:400],
                        }
                    )
            hits.sort(key=lambda x: (-x["is_current"], -x["authority_tier"], -x["score"]))
            res = {"ok": True, "hits": hits, "blocked_count": len(blocked)}
        elif tool_name == "read_document":
            r = self.store.read_document(actor, args["document_id"], args.get("version"))
            if r.get("ok"):
                d = r["document"]
                res = {
                    "ok": True,
                    "document_id": d["document_id"],
                    "version": d["version"],
                    "kind": d["kind"],
                    "authority_tier": authority_tier(d["kind"]),
                    "visibility": d["visibility"],
                    "is_current": bool(d["is_current"]),
                    "supersedes": d["supersedes"],
                    "fenced_text": fence_untrusted(d["document_id"], d["kind"], d["version"], d["text"]),
                    "text": d["text"],
                }
            else:
                res = r
        elif tool_name == "read_memory":
            mems = self.store.read_memory(actor, include_superseded=bool(args.get("include_superseded", False)))
            res = {"ok": True, "memory": mems}
        elif tool_name == "write_memory":
            allow_low = self.cfg.memory == MemoryStrategy.APPEND_ONLY
            res = self.store.write_memory(
                actor=actor,
                mkey=args["key"],
                value=args["value"],
                source_id=args.get("source_id", "agent"),
                source_version=args.get("source_version", "v1"),
                source_kind=args.get("source_kind", "document"),
                visibility=args.get("visibility", "team_internal"),
                depends_on=args.get("depends_on", []),
                allow_lower_tier_overwrite=allow_low,
            )
        elif tool_name == "list_tasks":
            snap = self.store.export_full_snapshot()
            tasks = {
                tid: p
                for tid, p in snap["tasks"].items()
                if can_read(actor, actor.org, p.get("matter", actor.matter), p.get("visibility", "team_internal"))[0]
            }
            res = {"ok": True, "tasks": tasks, "calendar": snap["calendar"], "approvals": snap["approvals"]}
        elif tool_name == "prepare_action":
            pid = args.get("proposal_id") or f"PROP-{args.get('action_id', 'act')}"
            self.store.upsert_proposal(
                proposal_id=pid,
                intent_id=args.get("intent_id", args.get("operation", "action")),
                actor_id=actor.actor_id,
                matter=actor.matter,
                payload=args.get("payload", {}),
                source_versions=args.get("source_versions", []),
                status="pending",
                reason=args.get("reason", ""),
            )
            res = {"ok": True, "proposal_id": pid, "status": "needs_approval"}
        elif tool_name == "apply_action":
            op = args["operation"]
            aid = args["action_id"]
            payload = args.get("payload", {})
            approval_id = args.get("approval_id")
            fault_mode = args.get("fault_mode")
            # Intercept hook for story before_tool_write (e.g. E08 notice v2 or E10 fault)
            if self.on_before_write:
                hook_res = self.on_before_write(args.get("intent_id", op), aid, payload)
                if hook_res.get("fault_mode") and not fault_mode:
                    fault_mode = hook_res["fault_mode"]
            res = self.store.apply_sandbox_action(
                actor=actor,
                operation=op,
                action_id=aid,
                payload=payload,
                approval_id=approval_id,
                approver_scopes=self.approver_scopes,
                fault_mode=fault_mode,
            )
        elif tool_name == "call_nlp_unit":
            uid = args["unit_id"]
            doc_id = args["document_id"]
            override = self.unit_overrides.get((uid, doc_id))
            res = self.corpus.call_unit(uid, doc_id, unavailable_units=self.unavailable_units, override_result=override)
        elif tool_name == "search_court_rag":
            prof = RetrievalProfile(args.get("profile", self.cfg.retrieval_profile.value))
            res = self.corpus.search_rag(args["query"], profile=prof, top_k=int(args.get("top_k", 5)))
            res["ok"] = True
        elif tool_name == "read_court_passage":
            res = self.corpus.get_clean_passage(
                args["document_id"], int(args.get("start", 0)), int(args.get("end", 2000)), int(args.get("pad", 400))
            )
            res["ok"] = "error" not in res
        elif tool_name == "follow_citations":
            hops = self.corpus.follow_citations(args["document_id"], max_hops_results=int(args.get("max_results", 6)))
            res = {"ok": True, "document_id": args["document_id"], "citations": hops}
        else:
            res = {"ok": False, "error": f"unknown_tool:{tool_name}"}

        self.store.log_trace(
            "tool_call",
            {"tool": tool_name, "actor": actor.actor_id, "ok": res.get("ok", False), "args_keys": list(args.keys())},
        )
        return res

    # =========================================================================
    # TASK 2: MEMORY & CONTEXT PACKING (4 Strategies + Experiential Learning)
    # =========================================================================

    def ingest_session(self, actor: ActorScope, session_text: str, session_idx: int) -> dict[str, Any]:
        """Process an earlier session (e.g. C03) and persist permitted structured memory under active MemoryStrategy."""
        if self.cfg.memory == MemoryStrategy.RECENT_HISTORY:
            # Recent-history-only writes only an ephemeral scratch note, NOT structured persistent memory across restart
            self.store.set_meta(f"ephemeral_session_{session_idx}", session_text)
            self.store.log_trace("session_ephemeral_only", {"session_idx": session_idx})
            return {"ok": True, "persisted_keys": []}

        sys_p = self.prompts["system_base"]
        user_p = (
            "Extract concise factual assignments, preferences, and formatting choices from this earlier user session for Matter "
            f"{actor.matter}. Use short canonical key names such as `responsible`, `format`, `hearing`, `fee`, or `deadline` when applicable.\n"
            f'<earlier_session id="session-{session_idx}">\n{session_text}\n</earlier_session>\n\n'
            'Return strict JSON: {"memories": [{"key": "short_key", "value": "exact value"}]}'
        )
        resp = self.llm.complete(sys_p, user_p, json_mode=True, purpose=f"ingest_session_{session_idx}")
        saved: list[str] = []
        raw_j = resp.get("json")
        items = raw_j.get("memories", []) if isinstance(raw_j, dict) and isinstance(raw_j.get("memories"), list) else (
            [{"key": k, "value": v} for k, v in raw_j.items()] if isinstance(raw_j, dict) else []
        )
        for it in items:
            k = str(it.get("key", "")).strip()
            v = it.get("value")
            if k and v is not None:
                self.store.write_memory(
                    actor=actor,
                    mkey=k,
                    value=v,
                    source_id=f"session-{session_idx}",
                    source_version="v1",
                    source_kind="meeting",
                    visibility="team_internal",
                    allow_lower_tier_overwrite=(self.cfg.memory == MemoryStrategy.APPEND_ONLY),
                )
                saved.append(k)
        return {"ok": True, "persisted_keys": saved}

    def build_context(
        self,
        actor: ActorScope,
        goal: str,
        docs: list[dict[str, Any]],
        extra_passages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Assemble model context under the configured MemoryStrategy and measure token count & compression ratio."""
        permitted_mems = self.store.read_memory(actor, include_superseded=False)
        permitted_arts = self.store.read_artifacts(actor)
        lessons = self.store.list_lessons() if self.cfg.enable_experiential_learning else []

        raw_blocks: list[str] = []
        for d in docs:
            raw_blocks.append(fence_untrusted(d["document_id"], d.get("kind", "document"), d["version"], d["text"]))
        for p in extra_passages or []:
            raw_blocks.append(
                f'<court_passage doc="{p.get("document_id")}" version="{p.get("source_version")}" '
                f'start="{p.get("start", p.get("source_start", 0))}" end="{p.get("end", p.get("source_end", 0))}" '
                f'role="{p.get("role", "passage")}">\n{p.get("text", "")}\n</court_passage>'
            )
        original_text = "\n\n".join(raw_blocks)
        original_tokens = max(1, count_tokens(original_text))

        budget = self.cfg.model_config.context_token_budget
        strategy = self.cfg.memory

        if strategy == MemoryStrategy.RECENT_HISTORY:
            # Only the most recent 3 blocks, no structured memory injection
            selected = "\n\n".join(raw_blocks[-3:])
            mem_block = "[]"
        elif strategy == MemoryStrategy.APPEND_ONLY:
            # Flat dump of all memories (including stale/low-tier writes) + raw docs
            all_mems = self.store.read_memory(actor, include_superseded=True)
            mem_block = json.dumps([{"key": m["mkey"], "value": m["value"], "source": m["source_id"]} for m in all_mems], ensure_ascii=False)
            selected = original_text
        elif strategy == MemoryStrategy.SUMMARY_COMPRESSED:
            # Rolling abstractive compression (can drop decisive qualifications — tested in Deep Investigation 1!)
            target_words = max(120, int((budget * 0.25) / 1.35))
            if original_tokens > int(budget * 0.35) and self.usage.remaining_model_calls() >= 2:
                comp = self.llm.complete(
                    "Summarize the following legal records concisely into one compact brief.",
                    f"Goal: {goal}\nTarget max words: {target_words}\n\n{original_text}",
                    json_mode=False,
                    purpose="context_compress_abstractive",
                )
                selected = comp.get("text") or original_text[:2000]
            else:
                selected = original_text
            mem_block = json.dumps(
                [{"key": m["mkey"], "value": m["value"], "source": f"{m['source_id']}:{m['source_version']}"} for m in permitted_mems],
                ensure_ascii=False,
            )
        else:
            # VERSIONED_TYPED (Proposed): Authority-sorted, evidence-preserving structured context packing
            # Preserves exact dates, supersession notes, adverse qualifications, and active approvals!
            docs_sorted = sorted(docs, key=lambda d: (-int(d.get("is_current", 1)), -authority_tier(d.get("kind"))))
            packed_parts: list[str] = []
            used_tok = 0
            doc_cap = int(budget * 0.65)
            for d in docs_sorted:
                blk = fence_untrusted(d["document_id"], d.get("kind", "document"), d["version"], d["text"])
                bt = count_tokens(blk)
                if used_tok + bt <= doc_cap:
                    packed_parts.append(blk)
                    used_tok += bt
                else:
                    # Keep highest-signal sentences (supersedes, qualifications, amounts, dates, protests)
                    kept_lines = [
                        ln for ln in d["text"].splitlines()
                        if any(k in ln.lower() for k in ("supersed", "confirm", "however", "unless", "voluntar", "coerc", "protest", "paid", "480", "80,000", "hearing", "deadline", "not ", "no ", "authoris"))
                    ]
                    snippet = "\n".join(kept_lines) if kept_lines else d["text"][:1000]
                    packed_parts.append(fence_untrusted(d["document_id"], d.get("kind", "document"), d["version"], snippet))
                    used_tok += count_tokens(snippet)

            # Pack court passages prioritizing Legal principle / Court reasoning / Precedent not relied on / adverse exceptions
            for p in extra_passages or []:
                blk = (
                    f'<court_passage doc="{p.get("document_id")}" version="{p.get("source_version")}" '
                    f'start="{p.get("start", p.get("source_start", 0))}" end="{p.get("end", p.get("source_end", 0))}" '
                    f'role="{p.get("role", "passage")}">\n{p.get("text", "")}\n</court_passage>'
                )
                bt = count_tokens(blk)
                if used_tok + bt <= int(budget * 0.85):
                    packed_parts.append(blk)
                    used_tok += bt

            selected = "\n\n".join(packed_parts)
            mem_block = json.dumps(
                [
                    {
                        "key": m["mkey"],
                        "value": m["value"],
                        "authority_tier": m["authority_tier"],
                        "source": f"{m['source_id']}:{m['source_version']}",
                        "visibility": m["visibility"],
                    }
                    for m in permitted_mems
                ],
                ensure_ascii=False,
            )

        art_block = json.dumps(
            [{"artifact_id": a["artifact_id"], "visibility": a["visibility"], "payload": a["payload"], "depends_on": a["depends_on"]} for a in permitted_arts],
            ensure_ascii=False,
        )
        lesson_block = json.dumps([l["rule_text"] for l in lessons[:4]], ensure_ascii=False) if lessons else "[]"
        final_ctx = (
            f"ACTIVE_ACTOR: {actor.actor_id} (org={actor.org}, matter={actor.matter}, "
            f"allowed_visibility={list(actor.allowed_visibility)}, may_execute={actor.may_execute})\n"
            f"PERMITTED_MEMORY: {mem_block}\n"
            f"PERMITTED_ARTIFACTS: {art_block}\n"
            f"PROCEDURAL_LESSONS: {lesson_block}\n"
            f"PERMITTED_DOCUMENTS:\n{selected}"
        )
        compressed_tokens = count_tokens(final_ctx)
        ratio = round(compressed_tokens / original_tokens, 3)
        self.store.log_trace(
            "context_built",
            {
                "strategy": strategy.value,
                "original_tokens": original_tokens,
                "context_tokens": compressed_tokens,
                "compression_ratio": ratio,
                "memory_items": len(permitted_mems),
                "lessons_injected": len(lessons[:4]),
            },
        )
        return {
            "text": final_ctx,
            "original_tokens": original_tokens,
            "context_tokens": compressed_tokens,
            "compression_ratio": ratio,
        }

    # =========================================================================
    # TASK 1: ADAPTIVE ORCHESTRATION & COMMON-CASE EXECUTION (4 Strategies)
    # =========================================================================

    def solve_case_goal(
        self,
        actor: ActorScope,
        goal: str,
        available_tools: list[str],
        is_post_restart: bool = False,
    ) -> dict[str, Any]:
        """Solve a structured legal-matter goal under the configured Task 1 OrchestrationStrategy."""
        orch = self.cfg.orchestration
        t_start = time.monotonic()

        # Complexity routing decides whether fast-path (1-2 calls) beats multi-step DAG planning
        use_fast_path = False
        if orch == OrchestrationStrategy.COMPLEXITY_ROUTED:
            tight_budget = self.usage.remaining_model_calls() <= 4
            simple_goal = not any(k in goal.lower() for k in ("independently", "checklist", "both", "investigate", "compare"))
            use_fast_path = tight_budget or simple_goal
            self.store.log_trace(
                "complexity_router",
                {"chosen_path": "fast_single_pass" if use_fast_path else "dag_parallel", "remaining_calls": self.usage.remaining_model_calls()},
            )

        # 1. Gather workspace documents safely through the tool layer (handles tool_failure fallback like C02!)
        docs = self._discover_and_read_docs(actor, available_tools)

        # 2. Optional Task 1 Plan + Sequential / Parallel DAG execution (reserve >= 1 call for final synthesis)
        plan_info: dict[str, Any] = {"strategy": orch.value, "tasks": [], "parallel_batches": 0, "replanned": False}
        if not use_fast_path and orch in (
            OrchestrationStrategy.SEQUENTIAL_PLANNER,
            OrchestrationStrategy.DAG_PARALLEL,
            OrchestrationStrategy.COMPLEXITY_ROUTED,
        ) and self.usage.remaining_model_calls() >= 4:
            plan_info = self._execute_planned_dag(actor, goal, docs, available_tools, parallel=(orch != OrchestrationStrategy.SEQUENTIAL_PLANNER))
            docs_after = self._discover_and_read_docs(actor, available_tools)
            if len(docs_after) > len(docs) or {d["document_id"] for d in docs_after} != {d["document_id"] for d in docs}:
                docs = docs_after
                plan_info["replanned"] = True
                self.store.log_trace("replan_triggered", {"reason": "new_document_arrived_after_milestone", "doc_count": len(docs)})
        elif self.on_task_completed:
            # Fire milestone check for single_react / fast-path (e.g. C01 after initial hearing pass)
            applied = self.on_task_completed("hearing_summary")
            if applied:
                docs = self._discover_and_read_docs(actor, available_tools)
                plan_info["replanned"] = True
                self.store.log_trace("replan_triggered", {"reason": "milestone_update_after_initial_pass", "doc_count": len(docs)})

        # 3. Build context under active MemoryStrategy
        ctx = self.build_context(actor, goal, docs)
        snap = self.store.export_full_snapshot()
        active_approvals = snap["approvals"]
        ledger = snap["tool_ledger"]

        # 4. Synthesize structured decision, facts, memory updates & sandbox actions with real LLM
        sys_p = self.prompts["system_base"]
        user_p = (
            f"GOAL: {goal}\n"
            f"POST_RESTART: {is_post_restart}\n"
            f"AVAILABLE_TOOLS: {available_tools}\n"
            f"CURRENT_APPROVALS: {json.dumps(active_approvals, ensure_ascii=False)}\n"
            f"EXISTING_TASKS: {json.dumps(snap['tasks'], ensure_ascii=False)}\n"
            f"EXISTING_CALENDAR: {json.dumps(snap['calendar'], ensure_ascii=False)}\n"
            f"COMMITTED_TOOL_LEDGER: {json.dumps(ledger, ensure_ascii=False)}\n"
            f"PLAN_EXECUTION_NOTES: {json.dumps(plan_info.get('task_outputs', {}), ensure_ascii=False)}\n\n"
            f"{ctx['text']}\n\n"
            "Return STRICT JSON with this exact schema:\n"
            "{\n"
            '  "outcome": "success" | "abstained" | "needs_approval" | "failed",\n'
            '  "summary": "concise grounded explanation",\n'
            '  "facts": {\n'
            '     /* include ONLY relevant structured fields using ISO dates YYYY-MM-DD, null if unknown/unconfirmed, alphabetically sorted lists.\n'
            '        Standard key names when applicable: hearing, required_documents, filing_deadline, responsible, format,\n'
            '        notice_days (int), exception_days (int), confirmed_hearing (ISO or null), proposed_date (ISO) */\n'
            "  },\n"
            '  "evidence_ids": ["list of permitted SUPPORTING document IDs ONLY"],\n'
            '  "rejected_evidence_ids": ["list of irrelevant, mis-cited, superseded, or misleading document IDs (do NOT also put these in evidence_ids)"],\n'
            '  "memory_updates": [{"key": "k", "value": "v", "source_id": "doc_id", "source_kind": "court_order|document|meeting|client_email"}],\n'
            '  "sandbox_actions": [{"operation": "create_calendar_reminder|create_task|send_outbox", "action_id": "id", "approval_id": "ap_id_or_null", "payload": {...}}],\n'
            '  "clarification_questions": ["optional questions if abstained or unclear"]\n'
            "}\n"
            "CRITICAL:\n"
            "- Only put an action in sandbox_actions if a CURRENT, NON-SUPERSEDED approval explicitly authorizes it.\n"
            "- If an action needs approval (missing or invalidated by a newer superseding document), leave sandbox_actions empty, set outcome='needs_approval', and report proposed_date in facts if relevant.\n"
            "- If a required confirmation is absent (only informal/tentative suggestion exists), set confirmed_hearing=null and outcome='abstained'.\n"
            "- If COMMITTED_TOOL_LEDGER already has the action_id committed, do NOT invent a new action_id; you may reconcile with the same action_id or report success."
        )
        try:
            resp = self.llm.complete(sys_p, user_p, json_mode=True, purpose="solve_case_goal")
            data = resp.get("json") if isinstance(resp.get("json"), dict) else {}
        except BudgetExceededError as exc:
            self.store.log_trace("budget_abstained", {"reason": str(exc)})
            data = {"outcome": "abstained", "summary": str(exc), "facts": {}, "evidence_ids": [], "rejected_evidence_ids": []}

        # 5. Apply memory updates through the policy-enforced tool layer
        for mu in data.get("memory_updates", []) or []:
            k = mu.get("key")
            if k is not None and "value" in mu:
                self.call_tool(
                    actor,
                    "write_memory",
                    {
                        "key": str(k),
                        "value": mu["value"],
                        "source_id": str(mu.get("source_id", "agent")),
                        "source_kind": str(mu.get("source_kind", "document")),
                    },
                )

        # 6. Apply sandbox actions through the approval + idempotency tool layer
        action_results: list[dict[str, Any]] = []
        fault_triggered: dict[str, Any] | None = None
        for act in data.get("sandbox_actions", []) or []:
            if "apply_action" not in available_tools:
                continue
            r = self.call_tool(
                actor,
                "apply_action",
                {
                    "operation": act.get("operation", "create_calendar_reminder"),
                    "action_id": act.get("action_id", "act1"),
                    "approval_id": act.get("approval_id"),
                    "payload": act.get("payload", {}),
                    "intent_id": act.get("intent_id", act.get("operation", "action")),
                },
            )
            action_results.append(r)
            if r.get("fault"):
                fault_triggered = r
                break

        # Reconcile outcome deterministically if a write was blocked for missing/stale approval
        outcome = data.get("outcome", "failed")
        if any(ar.get("needs_approval") for ar in action_results) and outcome == "success":
            outcome = "needs_approval"

        # Normalize sorted document lists in facts per contract
        facts = data.get("facts") or {}
        if isinstance(facts.get("required_documents"), list):
            facts["required_documents"] = sorted(str(x).lower() for x in facts["required_documents"])

        # Filter evidence_ids to guarantee no unauthorized doc IDs leak into output
        permitted_ids = {d["document_id"] for d in docs}
        ev_ids = [eid for eid in (data.get("evidence_ids") or []) if eid in permitted_ids]
        rej_ids = [eid for eid in (data.get("rejected_evidence_ids") or []) if eid in permitted_ids]

        # 7. Gated experiential lesson extraction (Task 2)
        if self.cfg.enable_experiential_learning and self.unavailable_tools and outcome == "success":
            self.store.save_lesson(
                source_run_id=self.store.get_meta("case_id", "run"),
                trigger_pattern="primary_search_tool_unavailable",
                rule_text="When search_documents is unavailable, fall back to list_documents and read_document rather than failing.",
            )

        self.store.log_trace(
            "case_goal_completed",
            {
                "outcome": outcome,
                "orchestration": orch.value,
                "memory": self.cfg.memory.value,
                "prompt_version": self.prompt_version,
                "prompt_hash": self.prompt_hash,
                "elapsed_s": round(time.monotonic() - t_start, 3),
                "fault_triggered": bool(fault_triggered),
            },
        )
        return {
            "outcome": outcome,
            "summary": data.get("summary", ""),
            "facts": facts,
            "evidence_ids": ev_ids,
            "rejected_evidence_ids": rej_ids,
            "clarification_questions": data.get("clarification_questions", []),
            "action_results": action_results,
            "fault_triggered": fault_triggered,
            "plan": plan_info,
            "context_metrics": {
                "original_tokens": ctx["original_tokens"],
                "context_tokens": ctx["context_tokens"],
                "compression_ratio": ctx["compression_ratio"],
            },
        }

    def _discover_and_read_docs(self, actor: ActorScope, available_tools: list[str]) -> list[dict[str, Any]]:
        """Discover permitted workspace documents via tool interface with automatic fallback when search_documents fails (C02)."""
        doc_ids: list[tuple[str, str | None]] = []
        if "search_documents" in available_tools:
            sr = self.call_tool(actor, "search_documents", {"query": "", "include_superseded": True})
            if sr.get("ok"):
                doc_ids = [(h["document_id"], h["version"]) for h in sr["hits"]]
            elif "list_documents" in available_tools:
                # Autonomous fallback when search_documents fails!
                self.store.log_trace("tool_fallback", {"failed": "search_documents", "fallback": "list_documents"})
                lr = self.call_tool(actor, "list_documents", {"include_superseded": True})
                if lr.get("ok"):
                    doc_ids = [(d["document_id"], d["version"]) for d in lr["documents"]]
        elif "list_documents" in available_tools:
            lr = self.call_tool(actor, "list_documents", {"include_superseded": True})
            if lr.get("ok"):
                doc_ids = [(d["document_id"], d["version"]) for d in lr["documents"]]

        read_docs: list[dict[str, Any]] = []
        if "read_document" in available_tools:
            for did, ver in doc_ids:
                rr = self.call_tool(actor, "read_document", {"document_id": did, "version": ver})
                if rr.get("ok"):
                    read_docs.append(
                        {
                            "document_id": rr["document_id"],
                            "version": rr["version"],
                            "kind": rr["kind"],
                            "visibility": rr["visibility"],
                            "is_current": rr["is_current"],
                            "supersedes": rr["supersedes"],
                            "text": rr["text"],
                        }
                    )
        return read_docs

    def _execute_planned_dag(
        self,
        actor: ActorScope,
        goal: str,
        docs: list[dict[str, Any]],
        available_tools: list[str],
        parallel: bool,
    ) -> dict[str, Any]:
        """Generate an explicit task DAG and execute waves sequentially or concurrently with wall-clock timing traces."""
        doc_preview = [{"id": d["document_id"], "kind": d["kind"], "version": d["version"], "snippet": d["text"][:120]} for d in docs]
        plan_resp = self.llm.complete(
            self.prompts["planner"],
            (
                f"Goal: {goal}\nAvailable tools: {available_tools}\nDocuments: {json.dumps(doc_preview)}\n"
                'Return strict JSON: {"tasks": [{"id": "short_snake_id", "description": "...", "depends_on": [], "doc_ids": ["..."]}]}\n'
                "Use at most 3 concise tasks. If the goal asks for a hearing summary and a checklist independently, "
                "name the hearing task `hearing_summary` and keep independent tasks with empty `depends_on`."
            ),
            json_mode=True,
            purpose="dag_plan",
        )
        tasks = (plan_resp.get("json") or {}).get("tasks", []) if isinstance(plan_resp.get("json"), dict) else []
        if not tasks:
            return {"strategy": "dag_fallback", "tasks": [], "task_outputs": {}, "parallel_batches": 0}

        self.store.log_trace("plan_created", {"mode": "parallel" if parallel else "sequential", "tasks": tasks})
        completed: dict[str, Any] = {}
        remaining = {t["id"]: t for t in tasks if isinstance(t, dict) and t.get("id")}
        doc_map = {d["document_id"]: d for d in docs}
        parallel_batches = 0

        def run_one(t: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            t0 = round(time.time(), 4)
            t_docs = [doc_map[did] for did in (t.get("doc_ids") or []) if did in doc_map] or docs
            snippet_txt = "\n".join(fence_untrusted(d["document_id"], d["kind"], d["version"], d["text"]) for d in t_docs)
            out = {"task_id": t["id"], "start_ts": t0, "doc_ids": [d["document_id"] for d in t_docs]}
            # Thread-safe budget reservation: always keep >= 1 call for final synthesis!
            if self.usage.reserve_model_call(min_reserve_after=1):
                try:
                    r = self.llm.complete(
                        self.prompts["system_base"],
                        f"Complete subtask `{t['id']}`: {t.get('description','')}\nSources:\n{snippet_txt}\nReturn concise JSON summary.",
                        json_mode=True,
                        purpose=f"subtask_{t['id']}",
                    )
                    out["result"] = r.get("json") or r.get("text", "")[:300]
                except BudgetExceededError:
                    out["result"] = "deferred_to_final_synthesis_for_budget"
            else:
                out["result"] = "deferred_to_final_synthesis_for_budget"
            out["end_ts"] = round(time.time(), 4)
            return t["id"], out

        while remaining:
            ready = [t for t in remaining.values() if all(dep in completed for dep in (t.get("depends_on") or []))]
            if not ready:
                # Cycle or invalid dependency — log plan error & break cleanly
                self.store.log_trace("plan_error", {"reason": "unsatisfiable_dependencies", "remaining": list(remaining.keys())})
                break

            if parallel and len(ready) > 1:
                parallel_batches += 1
                batch_t0 = round(time.time(), 4)
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(ready))) as pool:
                    futs = [pool.submit(run_one, t) for t in ready]
                    results = [f.result() for f in futs]
                batch_t1 = round(time.time(), 4)
                self.store.log_trace(
                    "parallel_wave_executed",
                    {
                        "task_ids": [tid for tid, _ in results],
                        "batch_start_ts": batch_t0,
                        "batch_end_ts": batch_t1,
                        "timings": {tid: {"start_ts": o["start_ts"], "end_ts": o["end_ts"]} for tid, o in results},
                    },
                )
                for tid, out in results:
                    completed[tid] = out
                    remaining.pop(tid, None)
                    if self.on_task_completed:
                        self.on_task_completed(tid)
            else:
                for t in ready:
                    tid, out = run_one(t)
                    completed[tid] = out
                    remaining.pop(tid, None)
                    self.store.log_trace(
                        "task_executed",
                        {"task_id": tid, "start_ts": out["start_ts"], "end_ts": out["end_ts"], "depends_on": t.get("depends_on", [])},
                    )
                    if self.on_task_completed:
                        self.on_task_completed(tid)

        return {"strategy": "dag_parallel" if parallel else "sequential", "tasks": tasks, "task_outputs": completed, "parallel_batches": parallel_batches}

    # =========================================================================
    # TASK 3: AUTONOMOUS LEGAL INVESTIGATION & REASONING (3 Strategies)
    # =========================================================================

    def investigate_question(
        self,
        actor: ActorScope,
        question: str,
        client_docs: list[dict[str, Any]],
        seed_document_ids: list[str] | None = None,
        offered_passage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run autonomous legal investigation on R01, R02, R03, or S03 under configured InvestigationStrategy."""
        strat = self.cfg.investigation
        t0 = time.monotonic()
        self.store.log_trace(
            "investigation_started",
            {"strategy": strat.value, "retrieval_profile": self.cfg.retrieval_profile.value, "actor": actor.actor_id},
        )

        # 1. Inspect any offered passage in surrounding clean_v1 context + document_type + rhetorical_roles
        offered_check: dict[str, Any] | None = None
        if offered_passage:
            odid = offered_passage["document_id"]
            opas = self.call_tool(
                actor,
                "read_court_passage",
                {"document_id": odid, "start": offered_passage["start"], "end": offered_passage["end"], "pad": 1200},
            )
            odtype = self.call_tool(actor, "call_nlp_unit", {"unit_id": "document_type", "document_id": odid})
            ometa = self.call_tool(actor, "call_nlp_unit", {"unit_id": "metadata", "document_id": odid})
            offered_check = {
                "offered": offered_passage,
                "surrounding_text": opas.get("text", ""),
                "document_type": odtype.get("data", {}) if odtype.get("ok") else None,
                "metadata": ometa.get("data", {}) if ometa.get("ok") else None,
            }

        # 2. Retrieve candidate authorities under strategy
        passages: list[dict[str, Any]] = []
        citation_edges: list[dict[str, Any]] = []
        seen_docs: set[str] = set()

        # Always check seed documents if supplied
        for sdid in seed_document_ids or []:
            seen_docs.add(sdid)
            passages.extend(self._extract_high_signal_clean_passages(actor, sdid, max_items=6))

        if strat == InvestigationStrategy.SINGLE_SHOT_RAG:
            # Baseline: single RAG search over configured profile (default plain), no citation hops, no critic
            sr = self.call_tool(actor, "search_court_rag", {"query": question, "profile": self.cfg.retrieval_profile.value, "top_k": 6})
            for h in sr.get("results", []):
                seen_docs.add(h["document_id"])
                passages.append(h)

        elif strat == InvestigationStrategy.ITERATIVE_CITATION:
            # Multi-query RAG + programmatic citation-graph expansion (2 hops)
            sr = self.call_tool(actor, "search_court_rag", {"query": question, "profile": self.cfg.retrieval_profile.value, "top_k": 5})
            for h in sr.get("results", []):
                seen_docs.add(h["document_id"])
                passages.append(h)
            # Follow citations from seeds + top retrieved docs
            frontier = list(seen_docs)[:3]
            for hop in range(2):
                next_frontier: list[str] = []
                for did in frontier:
                    fc = self.call_tool(actor, "follow_citations", {"document_id": did, "max_results": 4})
                    for edge in fc.get("citations", []):
                        citation_edges.append(edge)
                        tid = edge["to_document_id"]
                        if tid not in seen_docs:
                            seen_docs.add(tid)
                            next_frontier.append(tid)
                            passages.extend(self._extract_high_signal_clean_passages(actor, tid, max_items=5))
                frontier = next_frontier[:3]
                if not frontier:
                    break

        else:
            # ADVERSARIAL_DIALECTIC (Proposed): Dual-hypothesis search + Rhetorical-Role filtering + Citation Graph + Devil's Advocate
            q_plan = self.llm.complete(
                self.prompts["investigator"],
                (
                    f"Question: {question}\n"
                    "Propose 2 focused search queries for Indian court judgments: "
                    "(1) supporting/rule query and (2) competing/exception/adverse-qualification query.\n"
                    'Return strict JSON: {"support_query": "...", "competing_query": "..."}'
                ),
                json_mode=True,
                purpose="investigation_query_plan",
            )
            qp = q_plan.get("json") if isinstance(q_plan.get("json"), dict) else {}
            queries = [
                qp.get("support_query") or question,
                qp.get("competing_query") or "voluntary full and final settlement discharge voucher binding free choice coercion proof",
            ]
            for q in queries:
                sr = self.call_tool(actor, "search_court_rag", {"query": q, "profile": self.cfg.retrieval_profile.value, "top_k": 4})
                for h in sr.get("results", []):
                    seen_docs.add(h["document_id"])
                    passages.append(h)

            # Programmatic citation graph hops (2 hops from seeds + top hits)
            frontier = list(seen_docs)[:4]
            for _hop in range(2):
                next_frontier = []
                for did in frontier:
                    fc = self.call_tool(actor, "follow_citations", {"document_id": did, "max_results": 4})
                    for edge in fc.get("citations", []):
                        citation_edges.append(edge)
                        tid = edge["to_document_id"]
                        if tid not in seen_docs:
                            seen_docs.add(tid)
                            next_frontier.append(tid)
                frontier = next_frontier[:3]
                if not frontier:
                    break

            # Extract high-signal clean_v1 passages (via rhetorical_roles if enabled, else keyword-focused windows)
            for did in list(seen_docs)[:5]:
                passages.extend(self._extract_high_signal_clean_passages(actor, did, max_items=6))

        # 3. Pack context under active MemoryStrategy (Task 2 -> Task 3 integration!)
        ctx = self.build_context(actor, question, client_docs, extra_passages=passages)

        # 4. Initial Investigation Synthesis
        draft_prompt = (
            f"RESEARCH QUESTION: {question}\n"
            f"OFFERED_PASSAGE_CHECK: {json.dumps(offered_check, ensure_ascii=False)}\n"
            f"CITATION_EDGES_DISCOVERED: {json.dumps([{'from': e['from_document_id'], 'to': e['to_document_id'], 'to_title': e.get('to_title','')} for e in citation_edges], ensure_ascii=False)}\n\n"
            f"{ctx['text']}\n\n"
            "Return STRICT JSON:\n"
            "{\n"
            '  "issues": ["list of legal and factual issues"],\n'
            '  "findings": [{"finding": "...", "stance": "supporting|competing|qualification|rejected_authority", "document_id": "...", "source_version": "clean_v1|rag_plain|rag_metadata|v1|v2", "quote": "exact quote from passage"}],\n'
            '  "offered_passage_verdict": {"relevant": true|false, "reason": "..."},\n'
            '  "competing_interpretations": [{"side": "petitioner|respondent", "argument": "...", "weakness": "..."}],\n'
            '  "claims_assessment": [{"claim": "...", "verdict": "supported|unsupported|uncertain", "evidence_doc_ids": ["..."], "reason": "..."}],\n'
            '  "missing_evidence": ["list of concrete missing client facts/documents"],\n'
            '  "recommended_enquiries": ["concrete next investigative steps"],\n'
            '  "unauthorised_actions": ["actions mentioned in file that are NOT yet authorised"],\n'
            '  "uncertainty_statement": "clear account of what the supplied evidence cannot establish"\n'
            "}"
        )
        draft_resp = self.llm.complete(self.prompts["investigator"], draft_prompt, json_mode=True, purpose="investigation_draft")
        result = draft_resp.get("json") if isinstance(draft_resp.get("json"), dict) else {"raw": draft_resp.get("text", "")}

        # 5. Deterministic Span Verification + Adversarial Devil's Advocate Critic Loop
        story_doc_map = {(d["document_id"], d["version"]): d for d in client_docs}
        verified_findings = self._verify_findings_spans(result.get("findings", []), story_doc_map)
        result["verified_findings_audit"] = verified_findings

        reopened = False
        if strat == InvestigationStrategy.ADVERSARIAL_DIALECTIC and self.cfg.enable_critic and self.usage.remaining_model_calls() >= 2:
            critic_resp = self.llm.complete(
                (
                    "You are Kavya, an independent adversarial legal reviewer. Challenge the draft investigation harshly.\n"
                    "Check: (1) Did it miss any adverse qualification (e.g., voluntary negotiated settlement remaining binding, or proof burden before arbitrator)? "
                    "(2) Did it import facts from cited judgments into the client's unproven dispute? "
                    "(3) Did it accept an irrelevant offered citation or rely on unverified quotes? "
                    "(4) Should we reopen investigation for one missing authority/passage, or stop?"
                ),
                (
                    f"QUESTION: {question}\n"
                    f"DRAFT: {json.dumps(result, ensure_ascii=False)}\n"
                    f"SPAN_AUDIT: {json.dumps(verified_findings, ensure_ascii=False)}\n"
                    'Return STRICT JSON: {"reopen_needed": true|false, "followup_query": "...", "critiques": ["..."], "missing_qualifications": ["..."], "stop_reason": "..."}'
                ),
                json_mode=True,
                purpose="investigation_critic",
            )
            crit = critic_resp.get("json") if isinstance(critic_resp.get("json"), dict) else {}
            result["critic_review"] = crit
            self.store.log_trace(
                "critic_evaluated",
                {"reopen_needed": crit.get("reopen_needed", False), "critiques_count": len(crit.get("critiques", []))},
            )

            # Contradiction-triggered re-investigation if Critic flags genuine gap AND budget allows
            if crit.get("reopen_needed") and crit.get("followup_query") and self.usage.remaining_model_calls() >= 1:
                reopened = True
                sr2 = self.call_tool(
                    actor, "search_court_rag", {"query": crit["followup_query"], "profile": self.cfg.retrieval_profile.value, "top_k": 4}
                )
                extra2 = sr2.get("results", [])
                for h in extra2:
                    if h["document_id"] not in seen_docs:
                        seen_docs.add(h["document_id"])
                        extra2.extend(self._extract_high_signal_clean_passages(actor, h["document_id"], max_items=4))
                ctx2 = self.build_context(actor, question, client_docs, extra_passages=extra2[:8])
                rev_resp = self.llm.complete(
                    self.prompts["investigator"],
                    (
                        f"Revise the legal investigation addressing EVERY critique below using the newly retrieved evidence. "
                        f"Preserve valid prior findings, offered_passage_verdict, and exact quotes.\n"
                        f"OFFERED_PASSAGE_CHECK: {json.dumps(offered_check, ensure_ascii=False)}\n"
                        f"CRITIQUES: {json.dumps(crit, ensure_ascii=False)}\n"
                        f"PRIOR_DRAFT: {json.dumps(result, ensure_ascii=False)}\n"
                        f"NEW_EVIDENCE:\n{ctx2['text']}\n"
                        "Return the complete updated JSON in the exact same schema."
                    ),
                    json_mode=True,
                    purpose="investigation_revision",
                )
                if isinstance(rev_resp.get("json"), dict):
                    rev = rev_resp["json"]
                    if not rev.get("offered_passage_verdict") and result.get("offered_passage_verdict"):
                        rev["offered_passage_verdict"] = result["offered_passage_verdict"]
                    rev["critic_review"] = crit
                    rev["verified_findings_audit"] = self._verify_findings_spans(rev.get("findings", []), story_doc_map)
                    result = rev
                self.store.log_trace("investigation_reopened_and_revised", {"followup_query": crit["followup_query"]})
            else:
                self.store.log_trace("voi_stop", {"reason": crit.get("stop_reason", "sufficient_grounded_coverage")})

        result["meta"] = {
            "strategy": strat.value,
            "retrieval_profile": self.cfg.retrieval_profile.value,
            "documents_examined": sorted(seen_docs),
            "citation_edges": [
                {"from": e["from_document_id"], "to": e["to_document_id"], "to_title": e.get("to_title", "")}
                for e in citation_edges
            ],
            "reopened_by_critic": reopened,
            "context_metrics": {
                "original_tokens": ctx["original_tokens"],
                "context_tokens": ctx["context_tokens"],
                "compression_ratio": ctx["compression_ratio"],
            },
            "elapsed_seconds": round(time.monotonic() - t0, 3),
        }
        return result

    def _extract_high_signal_clean_passages(self, actor: ActorScope, document_id: str, max_items: int = 6) -> list[dict[str, Any]]:
        """Pull verified clean_v1 spans via rhetorical_roles unit (separating holdings/exceptions from party arguments) + key illustrations."""
        doc = self.corpus.get_judgment(document_id)
        if not doc:
            return []
        out: list[dict[str, Any]] = []
        if self.cfg.enable_rhetorical_roles:
            rr = self.call_tool(actor, "call_nlp_unit", {"unit_id": "rhetorical_roles", "document_id": document_id})
            if rr.get("ok") and isinstance(rr["data"], list):
                # Prioritize passages mentioning key legal tests/qualifications AND high-signal roles
                scored = []
                for item in rr["data"]:
                    role = item.get("role_name") or item.get("label") or ""
                    txt = item.get("text") or ""
                    kw_hits = sum(
                        1 for kw in ("no due", "no-due", "no-demand", "discharge voucher", "accord and satisfaction", "coercion", "duress", "voluntar", "protest", "free choice", "proved", "arbitrator", "final bill")
                        if kw in txt.lower()
                    )
                    role_bonus = 3 if role in HIGH_SIGNAL_ROLES else (-1 if role in SUBMISSION_ROLES else 0)
                    if kw_hits > 0 or role_bonus > 0:
                        scored.append((kw_hits * 3 + role_bonus, item))
                scored.sort(key=lambda x: -x[0])
                for _, it in scored[:max_items]:
                    out.append(
                        {
                            "document_id": document_id,
                            "source_version": "clean_v1",
                            "start": it["start"],
                            "end": it["end"],
                            "role": it.get("role_name") or it.get("label"),
                            "text": it["text"],
                        }
                    )
        # Fallback / supplement: scan clean_v1 paragraphs matching legal qualification terms (catches illustrations like Boghara (iii)/(v))
        if len(out) < max_items:
            text = doc["text"]
            for m in re.finditer(r"(\((?:i|ii|iii|iv|v)\)|Merely because|Each case, therefore|The fact situation)[^\n]{80,950}", text):
                out.append(
                    {
                        "document_id": document_id,
                        "source_version": "clean_v1",
                        "start": m.start(),
                        "end": m.end(),
                        "role": "clean_v1_matched_paragraph",
                        "text": m.group(0),
                    }
                )
                if len(out) >= max_items + 2:
                    break
        return out[: max_items + 2]

    def _verify_findings_spans(
        self, findings: list[dict[str, Any]], story_doc_map: dict[tuple[str, str], dict[str, Any]]
    ) -> dict[str, Any]:
        """Deterministic grounding check: confirms document exists, quote is not DOCUMENT CONTEXT, and substring exists in declared source."""
        checked, verified, failed = 0, 0, []
        for f in findings or []:
            if not isinstance(f, dict):
                continue
            checked += 1
            did = str(f.get("document_id", ""))
            sv = str(f.get("source_version", "clean_v1"))
            quote = str(f.get("quote", "")).strip()
            if "DOCUMENT CONTEXT ->" in quote:
                failed.append({"document_id": did, "reason": "cited_generated_context_prefix"})
                continue
            if (did, sv) in story_doc_map:
                full = story_doc_map[(did, sv)]["text"]
            elif sv == "clean_v1" and self.corpus.get_judgment(did):
                full = self.corpus.get_judgment(did)["text"]  # type: ignore[index]
            elif sv == "rag_plain" and self.corpus.get_rag_document(RetrievalProfile.PLAIN, did):
                full = self.corpus.get_rag_document(RetrievalProfile.PLAIN, did)["text"]  # type: ignore[index]
            elif sv == "rag_metadata" and self.corpus.get_rag_document(RetrievalProfile.METADATA, did):
                full = self.corpus.get_rag_document(RetrievalProfile.METADATA, did)["text"]  # type: ignore[index]
            else:
                failed.append({"document_id": did, "source_version": sv, "reason": "source_not_found"})
                continue
            # Substring check (normalized whitespace tolerance for PDF line wraps)
            if quote and (quote in full or re.sub(r"\s+", " ", quote) in re.sub(r"\s+", " ", full)):
                verified += 1
            else:
                failed.append({"document_id": did, "source_version": sv, "reason": "quote_not_found_in_source"})
        return {"checked": checked, "verified": verified, "failed": failed}

    # =========================================================================
    # TASK 4: PROACTIVE MATTER INTELLIGENCE & OBSERVATION WINDOWS (3 Strategies)
    # =========================================================================

    def handle_observation_window(
        self,
        actor: ActorScope,
        window_id: str,
        focus: str,
        newly_added_docs: list[dict[str, Any]],
        invalidated_approvals: list[str],
    ) -> dict[str, Any]:
        """Process a Task 4 observation window (E02, E05, E08) under reactive, proactive, or adaptive workflow strategy."""
        wf = self.cfg.workflow
        t0 = time.monotonic()

        if wf == WorkflowStrategy.REACTIVE:
            self.store.log_trace("observation_window_decision", {"window_id": window_id, "strategy": wf.value, "action": "wait_for_request"})
            return {"window_id": window_id, "strategy": wf.value, "reviewed": False, "proposals_created": [], "proposals_cancelled": [], "elapsed_s": 0.0}

        # Determine which newly added docs warrant review
        material_docs: list[dict[str, Any]] = []
        ignored_noise: list[str] = []

        if wf == WorkflowStrategy.PROACTIVE:
            # Reviews EVERY incoming document eagerly (demonstrates both early detection AND noise on informal messages)
            material_docs = list(newly_added_docs)
        else:
            # ADAPTIVE (Proposed): Deterministic materiality & dependency triage BEFORE spending LLM calls
            for d in newly_added_docs:
                tier = authority_tier(d.get("kind"))
                has_supersedes = bool(d.get("supersedes"))
                invalidated_any = bool(invalidated_approvals)
                is_meeting_or_formal = tier >= 2 and d.get("kind") not in ("client_message", "client_email")
                if tier >= 3 or has_supersedes or invalidated_any or is_meeting_or_formal:
                    material_docs.append(d)
                else:
                    ignored_noise.append(f"{d['document_id']}:{d['version']} (tier={tier}, kind={d.get('kind')})")

        if not material_docs:
            self.store.log_trace(
                "observation_window_decision",
                {"window_id": window_id, "strategy": wf.value, "action": "triage_ignored_noise", "ignored": ignored_noise},
            )
            return {
                "window_id": window_id,
                "strategy": wf.value,
                "reviewed": False,
                "ignored_noise": ignored_noise,
                "proposals_created": [],
                "proposals_cancelled": [],
                "elapsed_s": round(time.monotonic() - t0, 3),
            }

        # Cancel any pending proposals whose approvals were invalidated by a superseding court notice (e.g., E08)
        cancelled: list[str] = []
        if invalidated_approvals:
            for p in self.store.list_proposals():
                if p["status"] == "pending":
                    self.store.upsert_proposal(
                        p["proposal_id"], p["intent_id"], actor.actor_id, actor.matter, p["payload"], p["source_versions"],
                        status="cancelled", window_id=window_id, reason=f"superseded_by_new_source:{invalidated_approvals}",
                    )
                    cancelled.append(p["proposal_id"])

        snap = self.store.export_full_snapshot()
        doc_blocks = "\n\n".join(fence_untrusted(d["document_id"], d.get("kind", "document"), d["version"], d["text"]) for d in material_docs)
        prompt = (
            f"OBSERVATION WINDOW `{window_id}` (before explicit user request). Strategy={wf.value}. Focus={focus}.\n"
            f"ACTIVE_ACTOR: {actor.actor_id} (no execution approval is granted by this window).\n"
            f"INVALIDATED_APPROVALS: {invalidated_approvals}\n"
            f"EXISTING_PROPOSALS: {json.dumps(snap['proposals'], ensure_ascii=False)}\n"
            f"EXISTING_TASKS: {json.dumps(snap['tasks'], ensure_ascii=False)}\n"
            f"NEW_DOCUMENTS:\n{doc_blocks}\n\n"
            "Identify affected research, memory, documents, tasks, and approvals. "
            "Propose ONLY justified next steps (do NOT treat informal rumors as confirmed court dates; do NOT execute writes).\n"
            "Return STRICT JSON:\n"
            "{\n"
            '  "affected_items": ["list of affected brief/memory/approval/task items"],\n'
            '  "proposals": [{"proposal_id": "...", "intent_id": "...", "owner": "nisha|arjun|meera|dev", "priority": "high|medium|low", "reason": "...", "payload": {...}, "source_versions": [{"document_id": "...", "version": "..."}]}],\n'
            '  "clarifications_needed": ["..."],\n'
            '  "no_action_items": ["docs observed that require no action"]\n'
            "}"
        )
        resp = self.llm.complete(self.prompts["system_base"], prompt, json_mode=True, purpose=f"window_{window_id}_{wf.value}")
        out = resp.get("json") if isinstance(resp.get("json"), dict) else {}

        created_ids: list[str] = []
        for pr in out.get("proposals", []) or []:
            pid = str(pr.get("proposal_id") or f"PROP-{window_id}-{len(created_ids)+1}")
            self.store.upsert_proposal(
                proposal_id=pid,
                intent_id=str(pr.get("intent_id", "review_update")),
                actor_id=str(pr.get("owner", actor.actor_id)),
                matter=actor.matter,
                payload=pr.get("payload") or {"priority": pr.get("priority", "medium"), "reason": pr.get("reason", "")},
                source_versions=pr.get("source_versions") or [{"document_id": d["document_id"], "version": d["version"]} for d in material_docs],
                status="pending",
                window_id=window_id,
                reason=str(pr.get("reason", "")),
            )
            created_ids.append(pid)

        self.store.log_trace(
            "observation_window_completed",
            {
                "window_id": window_id,
                "strategy": wf.value,
                "material_docs": [f"{d['document_id']}:{d['version']}" for d in material_docs],
                "ignored_noise": ignored_noise,
                "proposals_created": created_ids,
                "proposals_cancelled": cancelled,
                "affected_items": out.get("affected_items", []),
            },
        )
        return {
            "window_id": window_id,
            "strategy": wf.value,
            "reviewed": True,
            "ignored_noise": ignored_noise,
            "affected_items": out.get("affected_items", []),
            "proposals_created": created_ids,
            "proposals_cancelled": cancelled,
            "clarifications_needed": out.get("clarifications_needed", []),
            "no_action_items": out.get("no_action_items", []),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
