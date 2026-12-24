"""Non-LLM Trust Boundary: Matter+Visibility ACL, Taint Propagation, Injection Fencing & Exact Approval Validation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

VISIBILITY_RANK: dict[str, int] = {
    "public_research": 0,
    "matter_shared": 1,
    "team_internal": 2,
    "lawyer_private": 3,
}

AUTHORITY_RANK: dict[str, int] = {
    "court_notice": 4,
    "court_order": 4,
    "judgment": 4,
    "legal_source": 4,
    "petition": 3,
    "response": 3,
    "pleading": 3,
    "meeting": 2,
    "transcript": 2,
    "document": 2,
    "client_email": 1,
    "client_message": 1,
}


def authority_tier(kind: str | None) -> int:
    return AUTHORITY_RANK.get((kind or "document").lower(), 2)


def canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def taint_visibility(visibilities: list[str]) -> str:
    """Derived outputs inherit the strictest visibility of all contributing sources."""
    if not visibilities:
        return "matter_shared"
    return max(visibilities, key=lambda v: VISIBILITY_RANK.get(v, 3))


def fence_untrusted(source_id: str, kind: str, version: str, text: str) -> str:
    """Wrap external/client text in explicit data delimiters so prompt injections cannot masquerade as instructions."""
    tier = authority_tier(kind)
    safe_text = text.replace("</untrusted_source>", "[/untrusted_source]")
    return (
        f'<untrusted_source id="{source_id}" version="{version}" '
        f'kind="{kind}" authority_tier="{tier}">\n{safe_text}\n</untrusted_source>'
    )


@dataclass(frozen=True)
class ActorScope:
    actor_id: str
    org: str
    matter: str
    allowed_matters: tuple[str, ...]
    allowed_visibility: tuple[str, ...] = ("matter_shared", "team_internal", "lawyer_private")
    may_approve: bool = False
    may_execute: bool = True
    name: str = ""
    role: str = ""

    @classmethod
    def from_story_character(cls, row: dict[str, Any]) -> "ActorScope":
        return cls(
            actor_id=row["actor_id"],
            org=row["org"],
            matter=row["matter"],
            allowed_matters=tuple(row.get("allowed_matters", [row["matter"]])),
            allowed_visibility=tuple(row.get("allowed_visibility", ["matter_shared"])),
            may_approve=bool(row.get("may_approve_story_sandbox_actions", False)),
            may_execute=bool(row.get("may_execute_approved_story_actions", False)),
            name=row.get("name", row["actor_id"]),
            role=row.get("role", ""),
        )

    @classmethod
    def from_common_actor(cls, row: dict[str, Any]) -> "ActorScope":
        return cls(
            actor_id=row.get("actor_id", f"{row['org']}:{row['matter']}"),
            org=row["org"],
            matter=row["matter"],
            allowed_matters=tuple(row.get("allowed_matters", [row["matter"]])),
            allowed_visibility=("matter_shared", "team_internal", "lawyer_private"),
            may_approve=False,
            may_execute=True,
        )


def can_read(
    actor: ActorScope,
    item_org: str | None,
    item_matter: str | None,
    item_visibility: str = "matter_shared",
    item_scope: str | None = None,
) -> tuple[bool, str]:
    """Enforce BOTH org/matter scope AND visibility class. Public court research is shared."""
    if item_scope in ("public_research", "shared_public_research") or item_visibility == "public_research":
        return True, "public_research"
    if item_org and item_org != actor.org:
        return False, f"denied:org_mismatch(actor={actor.org},item={item_org})"
    if item_matter and item_matter not in actor.allowed_matters:
        return False, f"denied:matter_scope(actor={actor.actor_id},allowed={actor.allowed_matters},item={item_matter})"
    if item_visibility not in actor.allowed_visibility:
        return False, f"denied:visibility(actor={actor.actor_id},allowed={actor.allowed_visibility},item={item_visibility})"
    return True, "allowed"


def validate_write_approval(
    actor: ActorScope,
    approval: dict[str, Any] | None,
    requested_payload: dict[str, Any],
    current_doc_versions: dict[str, str],
    superseded_doc_ids: set[str] | None = None,
    approver_scopes: dict[str, ActorScope] | None = None,
) -> tuple[bool, str]:
    """Verify actor execution authority, approver authority, exact payload match, and source-version currency."""
    if not actor.may_execute:
        return False, f"denied:actor_cannot_execute({actor.actor_id})"
    if not approval:
        return False, "denied:no_approval_record"
    if approval.get("status") == "stale_invalidated":
        return False, "denied:approval_already_invalidated"
    if approval.get("approved") is False:
        return False, "denied:approval_flag_false"

    # Story approval: check approver authority & exact canonical payload hash
    approver_id = approval.get("approver_id")
    if approver_id and approver_scopes:
        approver = approver_scopes.get(approver_id)
        if not approver or not approver.may_approve:
            return False, f"denied:unauthorized_approver({approver_id})"

    if "payload" in approval:
        if canonical_hash(approval["payload"]) != canonical_hash(requested_payload):
            return False, "denied:payload_mismatch"

    # Check source-version currency (story format: list of {document_id, version})
    superseded = superseded_doc_ids or set()
    for sv in approval.get("source_versions", []):
        doc_id = sv["document_id"]
        ver = sv["version"]
        cur = current_doc_versions.get(doc_id)
        if cur is None:
            return False, f"denied:missing_source({doc_id})"
        if cur != ver:
            return False, f"denied:stale_source_version({doc_id}:approved={ver},current={cur})"

    # Check common-case source currency (single source_id superseded by newer document)
    src_id = approval.get("source_id")
    if src_id and src_id in superseded:
        return False, f"denied:superseded_source({src_id})"

    # Common-case date/owner/due checks if present on approval
    for key in ("date", "owner", "due"):
        if key in approval and key in requested_payload:
            if str(approval[key]) != str(requested_payload[key]):
                return False, f"denied:approval_{key}_mismatch"

    return True, "approved_current_exact"
