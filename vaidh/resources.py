"""Public court corpus, 8 independent NLP units, dual RAG (plain/metadata + disk-cached BGE-M3), citation graph & span verifier."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from vaidh.config import PROJECT_ROOT, RetrievalProfile, resolve_data_dir

UNIT_IDS = (
    "metadata",
    "document_type",
    "ner",
    "citations",
    "rhetorical_roles",
    "extractive_summaries",
    "abstractive_summaries",
    "conclusions",
)

FORBIDDEN_PREFIX = "DOCUMENT CONTEXT ->"


class CorpusResources:
    """Lazy-loaded read-only access to the 230 court records, 8 independent units, and both RAG profiles."""

    def __init__(self, data_dir: Path | None = None, query_cache_path: Path | None = None):
        self.data_dir = data_dir or resolve_data_dir()
        self.query_cache_path = query_cache_path or (PROJECT_ROOT / "results" / "query_vec_cache.npz")
        self._judgments: dict[str, dict[str, Any]] | None = None
        self._sentences: dict[str, dict[int, dict[str, Any]]] | None = None
        self._source_mapping: dict[str, dict[str, Any]] | None = None
        self._units: dict[str, dict[str, dict[str, Any]]] = {}
        self._rag_chunks: dict[str, list[dict[str, Any]]] = {}
        self._rag_vectors: dict[str, np.ndarray] = {}
        self._rag_docs: dict[str, dict[str, dict[str, Any]]] = {}
        self._example_queries: dict[str, np.ndarray] | None = None
        self._cached_queries: dict[str, np.ndarray] | None = None
        self._bge_encoder: Any = None
        self._citation_index: dict[str, str] | None = None

    # --- Core court texts & source mapping ---

    @property
    def judgments(self) -> dict[str, dict[str, Any]]:
        if self._judgments is None:
            p = self.data_dir / "documents" / "judgments.jsonl"
            self._judgments = {}
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self._judgments[row["document_id"]] = row
        return self._judgments

    @property
    def source_mapping(self) -> dict[str, dict[str, Any]]:
        if self._source_mapping is None:
            p = self.data_dir / "documents" / "source_mapping.jsonl"
            self._source_mapping = {}
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self._source_mapping[row["document_id"]] = row
        return self._source_mapping

    def get_judgment(self, document_id: str) -> dict[str, Any] | None:
        return self.judgments.get(document_id)

    def get_clean_passage(self, document_id: str, start: int, end: int, pad: int = 0) -> dict[str, Any]:
        doc = self.get_judgment(document_id)
        if not doc:
            return {"error": f"document_not_found:{document_id}"}
        text = doc["text"]
        s = max(0, start - pad)
        e = min(len(text), end + pad)
        return {
            "document_id": document_id,
            "source_version": "clean_v1",
            "source_text_sha256": doc["text_sha256"],
            "title": doc.get("title", ""),
            "start": s,
            "end": e,
            "exact_span": text[start:end] if 0 <= start <= end <= len(text) else None,
            "text": text[s:e],
        }

    def get_sentences(self, document_id: str, sentence_ids: list[int] | None = None) -> list[dict[str, Any]]:
        if self._sentences is None:
            self._sentences = {}
            p = self.data_dir / "documents" / "sentences.jsonl"
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self._sentences[row["document_id"]] = {
                        s["sentence_id"]: s for s in row["sentences"]
                    }
        smap = self._sentences.get(document_id, {})
        if sentence_ids is None:
            return list(smap.values())
        return [smap[sid] for sid in sentence_ids if sid in smap]

    # --- 8 Independently Addressable Read-Only NLP Units ---

    def _load_unit(self, unit_id: str) -> dict[str, dict[str, Any]]:
        if unit_id not in UNIT_IDS:
            raise ValueError(f"Unknown unit_id: {unit_id}")
        if unit_id not in self._units:
            p = self.data_dir / "annotations" / f"{unit_id}.jsonl"
            store: dict[str, dict[str, Any]] = {}
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    store[row["document_id"]] = row
            self._units[unit_id] = store
        return self._units[unit_id]

    def list_units_manifest(self) -> list[dict[str, Any]]:
        manifest = json.loads((self.data_dir / "units" / "manifest.json").read_text(encoding="utf-8"))
        return manifest["units"]

    def call_unit(
        self,
        unit_id: str,
        document_id: str,
        unavailable_units: set[str] | None = None,
        override_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Independently addressable unit call. Missing/unavailable units report explicitly without affecting others."""
        if unit_id not in UNIT_IDS:
            return {"ok": False, "unit_id": unit_id, "document_id": document_id, "error": "invalid_unit_id"}
        if unavailable_units and unit_id in unavailable_units:
            return {"ok": False, "unit_id": unit_id, "document_id": document_id, "error": "unit_unavailable"}
        if override_result is not None:
            return {"ok": True, "overridden": True, **override_result}
        table = self._load_unit(unit_id)
        row = table.get(document_id)
        if not row:
            return {"ok": False, "unit_id": unit_id, "document_id": document_id, "error": "document_not_found"}
        return {
            "ok": True,
            "unit_id": unit_id,
            "document_id": row["document_id"],
            "source_version": row["source_version"],
            "source_text_sha256": row["source_text_sha256"],
            "annotation_status": row.get("annotation_status", "model_generated"),
            "data": row["data"],
        }

    def get_rhetorical_passages(
        self, document_id: str, roles: set[str] | None = None, max_items: int = 12
    ) -> list[dict[str, Any]]:
        """Filter clean_v1 passages by rhetorical role (e.g. Legal principle, Court reasoning, Precedent not relied on)."""
        res = self.call_unit("rhetorical_roles", document_id)
        if not res.get("ok"):
            return []
        items = res["data"]
        if roles:
            items = [x for x in items if (x.get("role_name") or x.get("label")) in roles]
        return items[:max_items]

    # --- Programmatic Citation Graph across the 230 judgments ---

    def _build_citation_index(self) -> dict[str, str]:
        if self._citation_index is not None:
            return self._citation_index
        idx: dict[str, str] = {}
        meta = self._load_unit("metadata")
        for doc_id, row in meta.items():
            d = row["data"]
            candidates = [
                d.get("case_name") or "",
                d.get("display_title") or "",
                self.judgments.get(doc_id, {}).get("title", ""),
                *(d.get("case_citations") or []),
                *(d.get("neutral_citations") or []),
            ]
            for c in candidates:
                norm = _norm_key(c)
                if len(norm) >= 6:
                    idx[norm] = doc_id
        self._citation_index = idx
        return idx

    def follow_citations(self, document_id: str, max_hops_results: int = 8) -> list[dict[str, Any]]:
        """Resolve outgoing citations from citations.jsonl to in-corpus document_ids (no hardcoded IDs)."""
        res = self.call_unit("citations", document_id)
        if not res.get("ok") or not isinstance(res["data"], list):
            return []
        cidx = self._build_citation_index()
        meta = self._load_unit("metadata")
        # Build token sets of titles for fuzzy legal case matching (e.g. "Boghara Polyfab", "Reshmi Constructions")
        title_tokens: list[tuple[str, str, set[str]]] = []
        for tid, mrow in meta.items():
            if tid == document_id:
                continue
            tname = mrow["data"].get("case_name") or self.judgments.get(tid, {}).get("title", "")
            toks = {w for w in _norm_key(tname).split() if len(w) >= 4 and w not in _STOP_LEGAL}
            if toks:
                title_tokens.append((tid, tname, toks))

        matches: list[dict[str, Any]] = []
        seen_targets: set[str] = set()
        for entry in res["data"]:
            if entry.get("scope") == "current_case":
                continue
            cname = entry.get("case_name") or ""
            ctext = entry.get("text") or ""
            ev_text = " ".join(entry.get("evidence_text") or [])
            probe = f"{cname} {ctext} {ev_text}"
            target_id: str | None = None
            target_title = ""

            # 1) Exact normalized citation / case-name hit
            for raw in (ctext, cname):
                nk = _norm_key(raw)
                if nk in cidx and cidx[nk] != document_id:
                    target_id = cidx[nk]
                    target_title = self.judgments.get(target_id, {}).get("title", "")
                    break

            # 2) Distinctive-party token overlap (>=2 distinctive tokens or 1 rare distinctive surname >=6 chars)
            if not target_id:
                ptoks = {w for w in _norm_key(probe).split() if len(w) >= 4 and w not in _STOP_LEGAL}
                best_score, best_match = 0.0, None
                for tid, tname, ttoks in title_tokens:
                    overlap = ptoks & ttoks
                    if not overlap:
                        continue
                    score = len(overlap) / max(1, min(len(ptoks), len(ttoks)))
                    if (len(overlap) >= 2 and score >= 0.4) or any(len(w) >= 6 and w in overlap for w in ttoks if len(ttoks) <= 4):
                        if score > best_score:
                            best_score = score
                            best_match = (tid, tname)
                if best_match:
                    target_id, target_title = best_match

            if target_id and target_id not in seen_targets:
                seen_targets.add(target_id)
                matches.append(
                    {
                        "from_document_id": document_id,
                        "to_document_id": target_id,
                        "to_title": target_title,
                        "citation_text": ctext,
                        "case_name": cname,
                        "evidence_ids": entry.get("evidence_ids", []),
                        "spans": entry.get("spans", []),
                        "evidence_text": entry.get("evidence_text", []),
                    }
                )
                if len(matches) >= max_hops_results:
                    break
        return matches

    # --- Dual RAG Profiles (plain & metadata) + Disk-Cached BGE-M3 ---

    def _load_rag(self, profile: RetrievalProfile) -> tuple[list[dict[str, Any]], np.ndarray]:
        p = profile.value
        if p not in self._rag_chunks:
            base = self.data_dir / "rag" / p
            with (base / "chunks.jsonl").open("r", encoding="utf-8") as f:
                self._rag_chunks[p] = [json.loads(line) for line in f]
            vecs = np.load(base / "embeddings.npy", allow_pickle=False).astype(np.float32)
            # Explicit L2 normalization because rag/metadata norms vary slightly (0.99975-1.00050)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self._rag_vectors[p] = vecs / norms
        return self._rag_chunks[p], self._rag_vectors[p]

    def get_rag_document(self, profile: RetrievalProfile, document_id: str) -> dict[str, Any] | None:
        p = profile.value
        if p not in self._rag_docs:
            docs: dict[str, dict[str, Any]] = {}
            with (self.data_dir / "rag" / p / "documents.jsonl").open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    docs[row["document_id"]] = row
            self._rag_docs[p] = docs
        return self._rag_docs[p].get(document_id)

    def _load_query_caches(self) -> None:
        if self._example_queries is None:
            self._example_queries = {}
            qfile = self.data_dir / "rag" / "query_examples.jsonl"
            vfile = self.data_dir / "rag" / "query_embeddings.npy"
            if qfile.exists() and vfile.exists():
                qvecs = np.load(vfile, allow_pickle=False).astype(np.float32)
                for i, line in enumerate(qfile.read_text(encoding="utf-8").splitlines()):
                    q = json.loads(line)["query"].strip()
                    self._example_queries[q] = qvecs[i]
        if self._cached_queries is None:
            self._cached_queries = {}
            if self.query_cache_path.exists():
                data = np.load(self.query_cache_path, allow_pickle=False)
                for k in data.files:
                    self._cached_queries[k] = data[k].astype(np.float32)

    def _encode_query(self, query: str) -> tuple[np.ndarray | None, str]:
        """Encode query with exact BAAI/bge-m3 revision, hitting precomputed + disk cache first."""
        self._load_query_caches()
        q = query.strip()
        if q in self._example_queries:  # type: ignore[operator]
            v = self._example_queries[q]  # type: ignore[index]
            return v / (np.linalg.norm(v) + 1e-12), "precomputed_example"
        qhash = hashlib.sha256(q.encode("utf-8")).hexdigest()[:24]
        if qhash in self._cached_queries:  # type: ignore[operator]
            v = self._cached_queries[qhash]  # type: ignore[index]
            return v / (np.linalg.norm(v) + 1e-12), "disk_cache_bge_m3"
        # Lazy-load BAAI/bge-m3 on CPU only on cache miss (7.7GB RAM-friendly)
        try:
            if self._bge_encoder is None:
                from sentence_transformers import SentenceTransformer

                enc_cfg = json.loads((self.data_dir / "rag" / "encoder.json").read_text(encoding="utf-8"))
                self._bge_encoder = SentenceTransformer(
                    enc_cfg["model_id"],
                    revision=enc_cfg["compatible_query_encoder_revision"],
                    device="cpu",
                )
            vec = self._bge_encoder.encode(
                q, normalize_embeddings=True, convert_to_numpy=True
            ).astype(np.float32)
            self._cached_queries[qhash] = vec  # type: ignore[index]
            self.query_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.query_cache_path, **self._cached_queries)  # type: ignore[arg-type]
            return vec, "bge_m3_cpu_live"
        except Exception:
            # ponytail: lexical fallback only if sentence-transformers/model weights unavailable; always flagged explicitly
            return None, "degraded_lexical_fallback"

    def search_rag(
        self,
        query: str,
        profile: RetrievalProfile = RetrievalProfile.METADATA,
        top_k: int = 6,
    ) -> dict[str, Any]:
        chunks, vecs = self._load_rag(profile)
        qvec, enc_mode = self._encode_query(query)
        results: list[dict[str, Any]] = []
        if qvec is not None:
            scores = vecs @ qvec
            top_idx = np.argsort(-scores)[:top_k]
            for idx in top_idx:
                c = chunks[int(idx)]
                results.append(
                    {
                        "chunk_id": c["chunk_id"],
                        "document_id": c["document_id"],
                        "source_version": c["source_version"],
                        "source_start": c["source_start"],
                        "source_end": c["source_end"],
                        "source_text_sha256": c["source_text_sha256"],
                        "score": round(float(scores[int(idx)]), 5),
                        # IMPORTANT: return ONLY exact court text, never generated DOCUMENT CONTEXT prefix as evidence
                        "text": c["text"],
                        "title": self.judgments.get(c["document_id"], {}).get("title", ""),
                    }
                )
        else:
            # Degraded lexical fallback over chunk text (+ context_text for metadata discovery ONLY)
            qtoks = {w for w in _norm_key(query).split() if len(w) >= 3}
            scored: list[tuple[float, int]] = []
            for i, c in enumerate(chunks):
                hay = c["text"] + (" " + (c.get("context_text") or "") if profile == RetrievalProfile.METADATA else "")
                htoks = set(_norm_key(hay).split())
                if not qtoks:
                    continue
                ov = len(qtoks & htoks) / len(qtoks)
                if ov > 0:
                    scored.append((ov, i))
            scored.sort(key=lambda x: -x[0])
            for sc, idx in scored[:top_k]:
                c = chunks[idx]
                results.append(
                    {
                        "chunk_id": c["chunk_id"],
                        "document_id": c["document_id"],
                        "source_version": c["source_version"],
                        "source_start": c["source_start"],
                        "source_end": c["source_end"],
                        "source_text_sha256": c["source_text_sha256"],
                        "score": round(float(sc), 5),
                        "text": c["text"],
                        "title": self.judgments.get(c["document_id"], {}).get("title", ""),
                    }
                )
        return {
            "profile": profile.value,
            "encoder_mode": enc_mode,
            "query": query,
            "results": results,
        }

    # --- Deterministic Span & Citation Integrity Verifier ---

    def verify_span(
        self,
        source_kind: str,
        document_id: str,
        source_version: str,
        start: int,
        end: int,
        quoted_text: str,
        story_docs: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        """Verify exact Unicode offset match in the declared source_version and reject generated prefix quotes."""
        if FORBIDDEN_PREFIX in quoted_text:
            return False, "rejected:generated_context_prefix_cited"
        full_text: str | None = None
        if source_kind == "court":
            if source_version == "clean_v1":
                doc = self.get_judgment(document_id)
                full_text = doc["text"] if doc else None
            elif source_version == "rag_plain":
                doc = self.get_rag_document(RetrievalProfile.PLAIN, document_id)
                full_text = doc["text"] if doc else None
            elif source_version == "rag_metadata":
                doc = self.get_rag_document(RetrievalProfile.METADATA, document_id)
                full_text = doc["text"] if doc else None
            else:
                return False, f"rejected:unknown_source_version({source_version})"
        elif source_kind == "story" and story_docs:
            doc = story_docs.get((document_id, source_version))
            full_text = doc["text"] if doc else None
        else:
            return False, f"rejected:unavailable_source({source_kind}:{document_id}:{source_version})"

        if full_text is None:
            return False, f"rejected:document_not_found({document_id}:{source_version})"
        if not (0 <= start <= end <= len(full_text)):
            return False, f"rejected:offset_out_of_bounds({start}:{end}/{len(full_text)})"
        actual = full_text[start:end]
        if actual != quoted_text:
            return False, "rejected:exact_span_mismatch"
        return True, "verified_exact_span"


_STOP_LEGAL = {
    "state", "union", "india", "limited", "private", "company", "corp", "corporation",
    "others", "another", "appeal", "civil", "court", "supreme", "high", "versus",
    "commissioner", "collector", "government", "national", "insurance", "general",
    "board", "municipal", "authority", "bank", "chief", "engineering", "works",
}


def _norm_key(s: Any) -> str:
    if isinstance(s, dict):
        s = s.get("text") or s.get("citation") or s.get("value") or ""
    elif not isinstance(s, str):
        s = str(s or "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()
