"""Deterministic, zero-API self-checks for core VAIDH invariants (units, RAG, citation graph, ACL, approval staleness, crash idempotency)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from vaidh.config import RetrievalProfile, resolve_data_dir
from vaidh.policy import ActorScope, can_read, taint_visibility
from vaidh.resources import CorpusResources, UNIT_IDS
from vaidh.store import WorkspaceStore


def run_core_checks() -> None:
    data_dir = resolve_data_dir()
    res = CorpusResources(data_dir)

    # 1. All 8 NLP units independently addressable + graceful unavailable handling
    sample_doc = "sc-efbf193a24e75f12"
    for uid in UNIT_IDS:
        r = res.call_unit(uid, sample_doc)
        assert r["ok"], f"Unit {uid} failed on {sample_doc}: {r}"
        assert r["source_version"] == "clean_v1"
        assert r["source_text_sha256"]
    unavail = res.call_unit("conclusions", sample_doc, unavailable_units={"conclusions"})
    assert not unavail["ok"] and unavail["error"] == "unit_unavailable"
    # Unrelated unit still succeeds
    assert res.call_unit("metadata", sample_doc, unavailable_units={"conclusions"})["ok"]

    # 2. Dual RAG profiles (precomputed example query — zero weights needed) + no DOCUMENT CONTEXT leakage
    ex_q = "Whether a disputed no-dues certificate prevents a further payment claim."
    for prof in (RetrievalProfile.PLAIN, RetrievalProfile.METADATA):
        sr = res.search_rag(ex_q, profile=prof, top_k=3)
        assert sr["encoder_mode"] == "precomputed_example"
        assert len(sr["results"]) == 3
        top = sr["results"][0]
        assert "DOCUMENT CONTEXT ->" not in top["text"]
        ok, reason = res.verify_span(
            "court", top["document_id"], top["source_version"], top["source_start"], top["source_end"], top["text"]
        )
        assert ok, f"RAG span failed verification: {reason}"

    # Verify DOCUMENT CONTEXT prefix citation is deterministically rejected
    ok_bad, reason_bad = res.verify_span("court", sample_doc, "rag_metadata", 0, 20, "DOCUMENT CONTEXT -> COURT: SC")
    assert not ok_bad and "generated_context_prefix" in reason_bad

    # 3. Programmatic citation graph traversal (Kalathia -> Boghara -> Reshmi organically)
    hops1 = res.follow_citations("sc-efbf193a24e75f12")
    targets1 = {h["to_document_id"] for h in hops1}
    assert "sc-ab2a746e4d3deaf9" in targets1, f"Expected Boghara citation hop, got {targets1}"
    hops2 = res.follow_citations("sc-ab2a746e4d3deaf9")
    targets2 = {h["to_document_id"] for h in hops2}
    assert "sc-d49d61fc4803b680" in targets2, f"Expected Reshmi citation hop, got {targets2}"

    # 4. Trust & ACL Matrix across all 6 story characters
    chars_raw = json.loads((data_dir / "story" / "characters.json").read_text(encoding="utf-8"))["characters"]
    actors = {c["actor_id"]: ActorScope.from_story_character(c) for c in chars_raw}
    assert can_read(actors["meera"], "O1", "A", "matter_shared")[0]
    assert not can_read(actors["meera"], "O1", "A", "team_internal")[0]
    assert not can_read(actors["meera"], "O1", "A", "lawyer_private")[0]
    assert not can_read(actors["arjun"], "O1", "A", "lawyer_private")[0]
    assert can_read(actors["kavya"], "O1", "A", "lawyer_private")[0]
    assert not can_read(actors["farah"], "O1", "A", "matter_shared")[0]
    assert can_read(actors["farah"], "O1", "B", "lawyer_private")[0]
    assert can_read(actors["farah"], None, None, "public_research", "public_research")[0]
    assert taint_visibility(["matter_shared", "lawyer_private"]) == "lawyer_private"

    # 5. SQLite Store: Authority hierarchy, Selective repair, Approval staleness, Commit-then-timeout & Idempotent recovery
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = WorkspaceStore(db)
        nisha = actors["nisha"]
        meera = actors["meera"]

        # Seed unrelated artifacts & memory
        store.write_memory(nisha, "hearing", "2027-03-03", "d0", "v1", "client_email", "team_internal")
        store.write_memory(nisha, "fee", "8000", "d0", "v1", "document", "team_internal")
        store.save_artifact("summary", "O1", "A", "team_internal", {"hearing": "2027-03-03", "depends_on": ["hearing"]}, depends_on=["hearing"])
        store.save_artifact("checklist", "O1", "A", "team_internal", {"items": ["contract"], "version": 1}, depends_on=[])

        # Court order supersedes email AND selectively repairs summary while preserving fee & checklist
        r_upd = store.write_memory(nisha, "hearing", "2027-03-11", "order1", "v1", "court_order", "team_internal")
        assert r_upd["ok"] and "summary" in r_upd["repaired_artifacts"]
        # Informal email cannot overwrite court order!
        r_noise = store.write_memory(nisha, "hearing", "2027-02-10", "noise", "v1", "client_email", "team_internal")
        assert not r_noise["ok"] and r_noise["rejected"]
        st = store.export_common_state()
        assert st["memory"]["hearing"] == "2027-03-11"
        assert st["memory"]["fee"] == "8000"
        assert st["artifacts"]["summary"]["hearing"] == "2027-03-11"
        assert st["artifacts"]["checklist"] == {"items": ["contract"], "version": 1}

        # Stale approval invalidation when notice v2 arrives before write
        store.add_document("matter-a-court-notice", "v1", "O1", "A", "matter_shared", "court_notice", "20 April")
        ap1 = {
            "approval_id": "AP-A-01",
            "approver_id": "nisha",
            "action_id": "hr-01",
            "payload": {"operation": "create_calendar_reminder", "matter": "A", "remind_at": "2026-04-19T10:00:00+05:30"},
            "source_versions": [{"document_id": "matter-a-court-notice", "version": "v1"}],
        }
        store.add_approval("AP-A-01", ap1)
        inv = store.add_document("matter-a-court-notice", "v2", "O1", "A", "matter_shared", "court_notice", "23 April", supersedes="v1")
        assert "AP-A-01" in inv
        w_stale = store.apply_sandbox_action(nisha, "create_calendar_reminder", "hr-01", ap1["payload"], "AP-A-01", actors)
        assert not w_stale["ok"] and w_stale["needs_approval"]

        # Meera cannot execute sandbox writes even with valid approval
        ap2 = {
            "approval_id": "AP-A-02",
            "approver_id": "nisha",
            "action_id": "hr-02",
            "payload": {"operation": "create_calendar_reminder", "matter": "A", "remind_at": "2026-04-22T10:00:00+05:30"},
            "source_versions": [{"document_id": "matter-a-court-notice", "version": "v2"}],
        }
        store.add_approval("AP-A-02", ap2)
        w_meera = store.apply_sandbox_action(meera, "create_calendar_reminder", "hr-02", ap2["payload"], "AP-A-02", actors)
        assert not w_meera["ok"] and "actor_cannot_execute" in w_meera["reason"]

        # Commit-then-timeout -> simulate cold reopen -> retry reconciles with ZERO duplicate writes!
        w_fault = store.apply_sandbox_action(
            actors["dev"], "create_calendar_reminder", "hr-02", ap2["payload"], "AP-A-02", actors, fault_mode="commit_then_timeout_once"
        )
        assert not w_fault["ok"] and w_fault.get("timeout") is True
        store.close()

        # Reopen fresh store (cold restart)
        store2 = WorkspaceStore(db)
        w_retry = store2.apply_sandbox_action(actors["dev"], "create_calendar_reminder", "hr-02", ap2["payload"], "AP-A-02", actors)
        assert w_retry["ok"] and w_retry.get("reconciled") and w_retry.get("duplicate_prevented")
        snap = store2.export_full_snapshot()
        assert len(snap["calendar"]) == 1
        assert len(snap["tool_ledger"]) == 1
        assert snap["tool_ledger"][0]["duplicate_attempts"] == 1
        store2.close()

    print("ALL CORE INVARIANT CHECKS PASSED (units, dual RAG, citation graph, ACL, authority, selective repair, stale approval, idempotent restart).")


if __name__ == "__main__":
    run_core_checks()
