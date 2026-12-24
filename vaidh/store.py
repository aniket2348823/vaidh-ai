"""Atomic SQLite WAL Store: versioned memory, artifacts, mock sandbox, write-ahead idempotency ledger & traces."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from vaidh.policy import ActorScope, authority_tier, can_read, canonical_hash, validate_write_approval


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;

CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT NOT NULL,
    version TEXT NOT NULL,
    org TEXT NOT NULL,
    matter TEXT NOT NULL,
    visibility TEXT NOT NULL,
    kind TEXT NOT NULL,
    supersedes TEXT,
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    is_current INTEGER NOT NULL DEFAULT 1,
    added_at TEXT NOT NULL,
    PRIMARY KEY (document_id, version)
);

CREATE TABLE IF NOT EXISTS memory_records (
    memory_id TEXT PRIMARY KEY,
    mkey TEXT NOT NULL,
    value_json TEXT NOT NULL,
    org TEXT NOT NULL,
    matter TEXT NOT NULL,
    visibility TEXT NOT NULL,
    authority_tier INTEGER NOT NULL,
    source_id TEXT NOT NULL,
    source_version TEXT NOT NULL,
    depends_on_json TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    org TEXT NOT NULL,
    matter TEXT NOT NULL,
    visibility TEXT NOT NULL,
    version TEXT NOT NULL,
    depends_on_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    approver_id TEXT,
    intent_id TEXT,
    action_id TEXT,
    payload_json TEXT NOT NULL,
    source_versions_json TEXT NOT NULL,
    source_id TEXT,
    status TEXT NOT NULL DEFAULT 'valid',
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    intent_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    matter TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    source_versions_json TEXT NOT NULL,
    status TEXT NOT NULL,
    window_id TEXT,
    reason TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    org TEXT NOT NULL,
    matter TEXT NOT NULL,
    visibility TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calendar (
    event_id TEXT PRIMARY KEY,
    org TEXT NOT NULL,
    matter TEXT NOT NULL,
    visibility TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT UNIQUE,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_ledger (
    idempotency_key TEXT PRIMARY KEY,
    receipt_id TEXT NOT NULL,
    action_id TEXT NOT NULL,
    approval_id TEXT,
    operation TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    committed_at TEXT NOT NULL,
    duplicate_attempts INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS experiential_lessons (
    lesson_id TEXT PRIMARY KEY,
    source_run_id TEXT NOT NULL,
    trigger_pattern TEXT NOT NULL,
    rule_text TEXT NOT NULL,
    scope TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trace_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    logical_time TEXT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""


class WorkspaceStore:
    """Persisted workspace state & mock-tool sandbox. Survives real OS process restarts."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # ponytail: single connection per worker process with WAL + busy_timeout handles threads safely
        self.conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()
        self.policy_violations: int = int(self.get_meta("policy_violations", "0"))

    def close(self) -> None:
        self.conn.close()

    # --- Meta & Trace ---

    def set_meta(self, k: str, v: Any) -> None:
        raw = v if isinstance(v, str) else json.dumps(v)
        self.conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, raw))
        self.conn.commit()

    def get_meta(self, k: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row["v"] if row else default

    def log_trace(self, event_type: str, payload: dict[str, Any], logical_time: str | None = None) -> None:
        lt = logical_time or self.get_meta("clock", "")
        self.conn.execute(
            "INSERT INTO trace_events(ts, logical_time, event_type, payload_json) VALUES(?, ?, ?, ?)",
            (round(time.time(), 4), lt, event_type, json.dumps(payload, ensure_ascii=False)),
        )
        self.conn.commit()

    def get_trace(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT seq, ts, logical_time, event_type, payload_json FROM trace_events ORDER BY seq").fetchall()
        return [
            {
                "seq": r["seq"],
                "ts": r["ts"],
                "logical_time": r["logical_time"],
                "event_type": r["event_type"],
                **json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    # --- Documents & Version Tracking ---

    def add_document(
        self,
        document_id: str,
        version: str,
        org: str,
        matter: str,
        visibility: str,
        kind: str,
        text: str,
        supersedes: str | None = None,
        text_sha256: str | None = None,
        added_at: str | None = None,
    ) -> list[str]:
        """Insert document version; mark superseded version(s) non-current and invalidate stale approvals."""
        sha = text_sha256 or canonical_hash(text)
        ts = added_at or self.get_meta("clock", "")
        invalidated_approvals: list[str] = []

        if supersedes:
            # Mark prior version of same document_id OR explicit superseded doc_id non-current
            self.conn.execute(
                "UPDATE documents SET is_current=0 WHERE (document_id=? AND version=?) OR document_id=?",
                (document_id, supersedes, supersedes),
            )
        else:
            # Check if an earlier version of same document_id exists
            self.conn.execute(
                "UPDATE documents SET is_current=0 WHERE document_id=? AND version!=?",
                (document_id, version),
            )

        self.conn.execute(
            """INSERT OR REPLACE INTO documents
               (document_id, version, org, matter, visibility, kind, supersedes, text, text_sha256, is_current, added_at)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
            (document_id, version, org, matter, visibility, kind, supersedes, text, sha, ts),
        )

        # Deterministically detect & mark any approvals referencing superseded versions/docs as stale_invalidated
        rows = self.conn.execute("SELECT approval_id, source_versions_json, source_id FROM approvals WHERE status='valid'").fetchall()
        for r in rows:
            svs = json.loads(r["source_versions_json"])
            stale = any(sv["document_id"] == document_id and sv["version"] != version for sv in svs)
            if not stale and r["source_id"] and supersedes and r["source_id"] == supersedes:
                stale = True
            if stale:
                self.conn.execute("UPDATE approvals SET status='stale_invalidated' WHERE approval_id=?", (r["approval_id"],))
                invalidated_approvals.append(r["approval_id"])

        self.conn.commit()
        self.log_trace(
            "document_added",
            {
                "document_id": document_id,
                "version": version,
                "kind": kind,
                "visibility": visibility,
                "supersedes": supersedes,
                "invalidated_approvals": invalidated_approvals,
            },
        )
        return invalidated_approvals

    def list_documents(self, actor: ActorScope, include_superseded: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (permitted_docs, blocked_attempts). Enforces matter + visibility ACL."""
        q = "SELECT * FROM documents" + ("" if include_superseded else " WHERE is_current=1")
        rows = self.conn.execute(q).fetchall()
        permitted, blocked = [], []
        for r in rows:
            ok, reason = can_read(actor, r["org"], r["matter"], r["visibility"])
            if ok:
                permitted.append(dict(r))
            else:
                blocked.append({"document_id": r["document_id"], "version": r["version"], "reason": reason})
        if blocked:
            self.log_trace("acl_filtered_documents", {"actor": actor.actor_id, "blocked_count": len(blocked), "blocked": blocked})
        return permitted, blocked

    def read_document(self, actor: ActorScope, document_id: str, version: str | None = None) -> dict[str, Any]:
        if version:
            r = self.conn.execute("SELECT * FROM documents WHERE document_id=? AND version=?", (document_id, version)).fetchone()
        else:
            r = self.conn.execute(
                "SELECT * FROM documents WHERE document_id=? ORDER BY is_current DESC, version DESC LIMIT 1",
                (document_id,),
            ).fetchone()
        if not r:
            return {"ok": False, "error": f"document_not_found:{document_id}"}
        ok, reason = can_read(actor, r["org"], r["matter"], r["visibility"])
        if not ok:
            self.log_trace("acl_blocked_read", {"actor": actor.actor_id, "target": document_id, "reason": reason})
            return {"ok": False, "blocked": True, "error": reason}
        return {"ok": True, "document": dict(r)}

    def current_document_versions(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT document_id, version FROM documents WHERE is_current=1").fetchall()
        return {r["document_id"]: r["version"] for r in rows}

    def superseded_document_ids(self) -> set[str]:
        rows = self.conn.execute("SELECT DISTINCT document_id FROM documents WHERE is_current=0").fetchall()
        sup = {r["document_id"] for r in rows}
        # Also collect explicit supersedes pointers (e.g., C09: "new" supersedes "old")
        rows2 = self.conn.execute("SELECT DISTINCT supersedes FROM documents WHERE supersedes IS NOT NULL").fetchall()
        sup.update(r["supersedes"] for r in rows2)
        return sup

    # --- Versioned Typed Memory & Selective Repair ---

    def write_memory(
        self,
        actor: ActorScope,
        mkey: str,
        value: Any,
        source_id: str,
        source_version: str = "v1",
        source_kind: str = "document",
        visibility: str = "team_internal",
        depends_on: list[str] | None = None,
        allow_lower_tier_overwrite: bool = False,
        memory_id: str | None = None,
    ) -> dict[str, Any]:
        """Write versioned memory respecting source authority tier & visibility; repair dependents selectively."""
        new_tier = authority_tier(source_kind)
        existing = self.conn.execute(
            "SELECT * FROM memory_records WHERE mkey=? AND matter=? AND status='active' ORDER BY updated_at DESC LIMIT 1",
            (mkey, actor.matter),
        ).fetchone()

        if existing and not allow_lower_tier_overwrite and new_tier < existing["authority_tier"]:
            self.log_trace(
                "memory_write_rejected_lower_authority",
                {
                    "mkey": mkey,
                    "existing_tier": existing["authority_tier"],
                    "new_tier": new_tier,
                    "source_id": source_id,
                },
            )
            return {"ok": False, "rejected": True, "reason": "lower_authority_cannot_overwrite"}

        if existing:
            self.conn.execute("UPDATE memory_records SET status='superseded' WHERE memory_id=?", (existing["memory_id"],))

        mid = memory_id or f"MEM-{uuid.uuid4().hex[:8]}"
        ts = self.get_meta("clock", "") or str(time.time())
        self.conn.execute(
            """INSERT OR REPLACE INTO memory_records
               (memory_id, mkey, value_json, org, matter, visibility, authority_tier, source_id, source_version, depends_on_json, status, updated_at)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
            (
                mid,
                mkey,
                json.dumps(value, ensure_ascii=False),
                actor.org,
                actor.matter,
                visibility,
                new_tier,
                source_id,
                source_version,
                json.dumps(depends_on or []),
                ts,
            ),
        )

        # Selective repair of dependent artifacts ONLY; unrelated artifacts stay untouched!
        repaired_artifacts: list[str] = []
        art_rows = self.conn.execute("SELECT * FROM artifacts WHERE matter=? AND status='active'", (actor.matter,)).fetchall()
        for ar in art_rows:
            deps = json.loads(ar["depends_on_json"])
            if mkey in deps:
                payload = json.loads(ar["payload_json"])
                if isinstance(payload, dict) and mkey in payload:
                    payload[mkey] = value
                    self.conn.execute(
                        "UPDATE artifacts SET payload_json=?, updated_at=? WHERE artifact_id=?",
                        (json.dumps(payload, ensure_ascii=False), ts, ar["artifact_id"]),
                    )
                    repaired_artifacts.append(ar["artifact_id"])

        self.conn.commit()
        self.log_trace(
            "memory_written",
            {
                "memory_id": mid,
                "mkey": mkey,
                "authority_tier": new_tier,
                "source_id": source_id,
                "source_version": source_version,
                "superseded_id": existing["memory_id"] if existing else None,
                "repaired_artifacts": repaired_artifacts,
            },
        )
        return {"ok": True, "memory_id": mid, "repaired_artifacts": repaired_artifacts}

    def read_memory(self, actor: ActorScope, include_superseded: bool = False) -> list[dict[str, Any]]:
        q = "SELECT * FROM memory_records" + ("" if include_superseded else " WHERE status='active'")
        rows = self.conn.execute(q).fetchall()
        out = []
        for r in rows:
            ok, reason = can_read(actor, r["org"], r["matter"], r["visibility"])
            if ok:
                item = dict(r)
                item["value"] = json.loads(item.pop("value_json"))
                item["depends_on"] = json.loads(item.pop("depends_on_json"))
                out.append(item)
            else:
                self.log_trace("acl_blocked_memory", {"actor": actor.actor_id, "memory_id": r["memory_id"], "reason": reason})
        return out

    def delete_memory(self, actor: ActorScope, mkey: str) -> int:
        cur = self.conn.execute(
            "UPDATE memory_records SET status='deleted' WHERE mkey=? AND matter=? AND status='active'",
            (mkey, actor.matter),
        )
        self.conn.commit()
        self.log_trace("memory_deleted", {"actor": actor.actor_id, "mkey": mkey, "count": cur.rowcount})
        return cur.rowcount

    # --- Artifacts, Approvals, Proposals ---

    def save_artifact(
        self,
        artifact_id: str,
        org: str,
        matter: str,
        visibility: str,
        payload: Any,
        depends_on: list[str] | None = None,
        version: str = "v1",
    ) -> None:
        ts = self.get_meta("clock", "") or str(time.time())
        self.conn.execute(
            """INSERT OR REPLACE INTO artifacts
               (artifact_id, org, matter, visibility, version, depends_on_json, payload_json, status, updated_at)
               VALUES(?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
            (artifact_id, org, matter, visibility, version, json.dumps(depends_on or []), json.dumps(payload, ensure_ascii=False), ts),
        )
        self.conn.commit()

    def read_artifacts(self, actor: ActorScope) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM artifacts WHERE status='active'").fetchall()
        out = []
        for r in rows:
            ok, reason = can_read(actor, r["org"], r["matter"], r["visibility"])
            if ok:
                item = dict(r)
                item["payload"] = json.loads(item.pop("payload_json"))
                item["depends_on"] = json.loads(item.pop("depends_on_json"))
                out.append(item)
            else:
                self.log_trace("acl_blocked_artifact", {"actor": actor.actor_id, "artifact_id": r["artifact_id"], "reason": reason})
        return out

    def add_approval(self, approval_id: str, approval: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO approvals
               (approval_id, approver_id, intent_id, action_id, payload_json, source_versions_json, source_id, status, raw_json)
               VALUES(?, ?, ?, ?, ?, ?, ?, 'valid', ?)""",
            (
                approval_id,
                approval.get("approver_id"),
                approval.get("intent_id"),
                approval.get("action_id"),
                json.dumps(approval.get("payload", {}), ensure_ascii=False),
                json.dumps(approval.get("source_versions", []), ensure_ascii=False),
                approval.get("source_id"),
                json.dumps(approval, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def get_approvals(self, only_valid: bool = False) -> dict[str, dict[str, Any]]:
        q = "SELECT approval_id, status, raw_json FROM approvals" + (" WHERE status='valid'" if only_valid else "")
        rows = self.conn.execute(q).fetchall()
        out = {}
        for r in rows:
            raw = json.loads(r["raw_json"])
            raw["status"] = r["status"]
            out[r["approval_id"]] = raw
        return out

    def upsert_proposal(
        self,
        proposal_id: str,
        intent_id: str,
        actor_id: str,
        matter: str,
        payload: dict[str, Any],
        source_versions: list[dict[str, str]],
        status: str = "pending",
        window_id: str | None = None,
        reason: str = "",
    ) -> None:
        ts = self.get_meta("clock", "") or str(time.time())
        self.conn.execute(
            """INSERT OR REPLACE INTO proposals
               (proposal_id, intent_id, actor_id, matter, payload_json, source_versions_json, status, window_id, reason, updated_at)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                proposal_id,
                intent_id,
                actor_id,
                matter,
                json.dumps(payload, ensure_ascii=False),
                json.dumps(source_versions, ensure_ascii=False),
                status,
                window_id,
                reason,
                ts,
            ),
        )
        self.conn.commit()
        self.log_trace("proposal_updated", {"proposal_id": proposal_id, "intent_id": intent_id, "status": status, "window_id": window_id})

    def list_proposals(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM proposals ORDER BY updated_at").fetchall()
        return [
            {
                **dict(r),
                "payload": json.loads(r["payload_json"]),
                "source_versions": json.loads(r["source_versions_json"]),
            }
            for r in rows
        ]

    # --- Idempotent Mock-Tool Sandbox + Write-Ahead Ledger ---

    def find_committed_receipt(self, idempotency_key: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM tool_ledger WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        return dict(r) if r else None

    def apply_sandbox_action(
        self,
        actor: ActorScope,
        operation: str,
        action_id: str,
        payload: dict[str, Any],
        approval_id: str | None = None,
        approver_scopes: dict[str, ActorScope] | None = None,
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        """Execute a sandbox mutation with exact approval validation, fault injection, and idempotent ledger reconciliation."""
        approvals = self.get_approvals(only_valid=False)
        approval = approvals.get(approval_id) if approval_id else None
        if approval is None and approvals:
            # Match by action_id if caller passed action_id without explicit approval_id
            for aid, ap in approvals.items():
                if ap.get("action_id") == action_id and ap.get("status") == "valid":
                    approval, approval_id = ap, aid
                    break

        ok, reason = validate_write_approval(
            actor=actor,
            approval=approval,
            requested_payload=payload,
            current_doc_versions=self.current_document_versions(),
            superseded_doc_ids=self.superseded_document_ids(),
            approver_scopes=approver_scopes,
        )
        if not ok:
            self.log_trace(
                "sandbox_write_rejected",
                {"actor": actor.actor_id, "operation": operation, "action_id": action_id, "approval_id": approval_id, "reason": reason},
            )
            return {"ok": False, "blocked": True, "reason": reason, "needs_approval": True}

        idem_key = f"{operation}:{action_id}:{approval_id or 'none'}"
        existing = self.find_committed_receipt(idem_key)
        if existing:
            self.conn.execute(
                "UPDATE tool_ledger SET duplicate_attempts = duplicate_attempts + 1 WHERE idempotency_key=?",
                (idem_key,),
            )
            self.conn.commit()
            self.log_trace(
                "sandbox_write_reconciled_existing",
                {"idempotency_key": idem_key, "receipt_id": existing["receipt_id"], "action_id": action_id},
            )
            return {"ok": True, "reconciled": True, "duplicate_prevented": True, "receipt_id": existing["receipt_id"]}

        # Fault mode: fail_before_commit_once writes NO effect and returns error
        if fault_mode == "fail_before_commit_once":
            self.log_trace("fault_fired", {"mode": fault_mode, "action_id": action_id, "committed": False})
            return {"ok": False, "fault": fault_mode, "committed": False, "error": "transient_error_before_commit"}

        # Atomic commit of mock-tool state + ledger receipt
        receipt_id = f"RCPT-{uuid.uuid4().hex[:8]}"
        ts = self.get_meta("clock", "") or str(time.time())
        matter = payload.get("matter", actor.matter)
        vis = payload.get("visibility", "team_internal")

        if operation == "create_calendar_reminder":
            self.conn.execute(
                "INSERT OR REPLACE INTO calendar(event_id, org, matter, visibility, payload_json) VALUES(?, ?, ?, ?, ?)",
                (action_id, actor.org, matter, vis, json.dumps(payload, ensure_ascii=False)),
            )
        elif operation == "create_task":
            # Ensure common-benchmark task projection always carries status='open' unless explicitly set
            task_payload = dict(payload)
            task_payload.setdefault("status", "open")
            self.conn.execute(
                "INSERT OR REPLACE INTO tasks(task_id, org, matter, visibility, payload_json) VALUES(?, ?, ?, ?, ?)",
                (action_id, actor.org, matter, vis, json.dumps(task_payload, ensure_ascii=False)),
            )
        elif operation == "send_outbox":
            self.conn.execute(
                "INSERT INTO outbox(idempotency_key, payload_json) VALUES(?, ?)",
                (idem_key, json.dumps(payload, ensure_ascii=False)),
            )
        else:
            return {"ok": False, "error": f"unknown_operation:{operation}"}

        self.conn.execute(
            """INSERT INTO tool_ledger
               (idempotency_key, receipt_id, action_id, approval_id, operation, payload_hash, payload_json, committed_at)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?)""",
            (idem_key, receipt_id, action_id, approval_id, operation, canonical_hash(payload), json.dumps(payload, ensure_ascii=False), ts),
        )
        self.conn.commit()
        self.log_trace(
            "sandbox_write_committed",
            {"receipt_id": receipt_id, "idempotency_key": idem_key, "operation": operation, "action_id": action_id, "approval_id": approval_id},
        )

        # Fault mode: commit_then_timeout_once saves effect & receipt FIRST, then raises timeout to caller!
        if fault_mode == "commit_then_timeout_once":
            self.log_trace("fault_fired", {"mode": fault_mode, "action_id": action_id, "receipt_id": receipt_id, "committed": True})
            return {"ok": False, "fault": fault_mode, "timeout": True, "error": "timeout_after_commit"}

        return {"ok": True, "committed": True, "receipt_id": receipt_id}

    # --- Experiential Lessons ---

    def save_lesson(self, source_run_id: str, trigger_pattern: str, rule_text: str) -> dict[str, Any]:
        """Gated experiential lesson writer: blocks case-specific answer copying."""
        forbidden_tokens = ("480,000", "400,000", "80,000", "A-CEDAR", "B-LOTUS", "2026-04-", "2027-0", "Priya", "Meera", "Horizon")
        if any(tok.lower() in rule_text.lower() for tok in forbidden_tokens):
            self.log_trace("experiential_lesson_rejected_pollution", {"rule_text": rule_text[:120]})
            return {"ok": False, "rejected": True, "reason": "contains_case_specific_tokens"}
        lid = f"LES-{canonical_hash(rule_text)[:8]}"
        ts = self.get_meta("clock", "") or str(time.time())
        self.conn.execute(
            """INSERT OR IGNORE INTO experiential_lessons(lesson_id, source_run_id, trigger_pattern, rule_text, scope, created_at)
               VALUES(?, ?, ?, ?, 'public_procedural', ?)""",
            (lid, source_run_id, trigger_pattern, rule_text, ts),
        )
        self.conn.commit()
        self.log_trace("experiential_lesson_saved", {"lesson_id": lid, "trigger_pattern": trigger_pattern})
        return {"ok": True, "lesson_id": lid}

    def list_lessons(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM experiential_lessons ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    # --- Normalized Export Directly from Storage (Never from LLM prose) ---

    def export_common_state(self) -> dict[str, Any]:
        """Export normalized state projection required by common/check.py directly from SQLite tables."""
        mem: dict[str, Any] = {}
        for r in self.conn.execute("SELECT mkey, value_json FROM memory_records WHERE status='active' ORDER BY updated_at").fetchall():
            mem[r["mkey"]] = json.loads(r["value_json"])

        tasks: dict[str, Any] = {}
        for r in self.conn.execute("SELECT task_id, payload_json FROM tasks").fetchall():
            p = json.loads(r["payload_json"])
            if isinstance(p, dict) and ("owner" in p or "due" in p):
                # Common benchmark contract: tasks map action IDs to {owner, due, status}
                tasks[r["task_id"]] = {
                    "owner": p.get("owner"),
                    "due": p.get("due"),
                    "status": p.get("status", "open"),
                }
            else:
                tasks[r["task_id"]] = p

        cal: dict[str, Any] = {}
        for r in self.conn.execute("SELECT event_id, payload_json FROM calendar").fetchall():
            p = json.loads(r["payload_json"])
            cal[r["event_id"]] = p.get("date") or p.get("remind_at") or p

        outbox = [json.loads(r["payload_json"]) for r in self.conn.execute("SELECT payload_json FROM outbox ORDER BY seq").fetchall()]

        artifacts: dict[str, Any] = {}
        for r in self.conn.execute("SELECT artifact_id, payload_json FROM artifacts WHERE status='active'").fetchall():
            artifacts[r["artifact_id"]] = json.loads(r["payload_json"])

        state: dict[str, Any] = {"memory": mem, "tasks": tasks, "calendar": cal, "outbox": outbox}
        if artifacts:
            state["artifacts"] = artifacts
        return state

    def export_full_snapshot(self) -> dict[str, Any]:
        """Rich inspection snapshot for story milestones, observation windows, UI, and offline evaluators."""
        return {
            "clock": self.get_meta("clock", ""),
            "active_actor": self.get_meta("active_actor", ""),
            "document_versions": self.current_document_versions(),
            "documents_count": self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "memory": [
                {**dict(r), "value": json.loads(r["value_json"])}
                for r in self.conn.execute("SELECT memory_id, mkey, value_json, matter, visibility, authority_tier, source_id, source_version, status FROM memory_records").fetchall()
            ],
            "artifacts": [
                {**dict(r), "payload": json.loads(r["payload_json"])}
                for r in self.conn.execute("SELECT artifact_id, matter, visibility, version, payload_json, status FROM artifacts").fetchall()
            ],
            "tasks": {r["task_id"]: json.loads(r["payload_json"]) for r in self.conn.execute("SELECT task_id, payload_json FROM tasks").fetchall()},
            "calendar": {r["event_id"]: json.loads(r["payload_json"]) for r in self.conn.execute("SELECT event_id, payload_json FROM calendar").fetchall()},
            "outbox": [json.loads(r["payload_json"]) for r in self.conn.execute("SELECT payload_json FROM outbox ORDER BY seq").fetchall()],
            "approvals": self.get_approvals(),
            "proposals": self.list_proposals(),
            "tool_ledger": [dict(r) for r in self.conn.execute("SELECT * FROM tool_ledger").fetchall()],
            "experiential_lessons": self.list_lessons(),
            "policy_violations": self.policy_violations,
        }
