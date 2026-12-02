"""Versioned source documents plus replaceable hybrid-search snapshots."""

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import Any

import yaml
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from qdrant_client import AsyncQdrantClient
from rank_bm25 import BM25Okapi

from kube_agent.guardrails import redact
from kube_agent.models import (
    Chunk,
    IncidentRecord,
    KnowledgeDocument,
    KnowledgeHit,
    SourceType,
    now,
)
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace
from kube_agent.vectors import VectorIndex


def digest(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_./-]+", text.lower()) or ["_"]


def split_document(doc: KnowledgeDocument) -> list[Chunk]:
    headers = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=400, chunk_overlap=60
    )
    chunks = []
    for section in headers.split_text(doc.text):
        heading = " > ".join(section.metadata.values()) or doc.title
        for text in splitter.split_text(section.page_content):
            body = f"{heading}\n\n{text}"
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc.document_id}@{doc.source_version}:{index}",
                    document_id=doc.document_id,
                    source_version=doc.source_version,
                    source_type=doc.source_type,
                    heading_path=heading,
                    chunk_index=index,
                    chunk_hash=digest(body),
                    text=body,
                    metadata=doc.model_dump(mode="json", exclude={"text", "before", "after"})
                    | {
                        "splitter_version": "heading-token400-overlap60-v1",
                        "deployment_generation_before": doc.before.get("metadata", {}).get(
                            "generation"
                        ),
                        "configuration_hash_before": doc.before.get("config_hash"),
                        "configuration_hash_after": doc.after.get("config_hash"),
                    },
                )
            )
    return chunks


def applicability(
    doc: KnowledgeDocument, scope: dict[str, str], facts: dict
) -> tuple[str, list[str]]:
    warnings = []
    if doc.last_reviewed_at and now() - doc.last_reviewed_at > timedelta(days=30):
        warnings.append("Human review is older than 30 days.")
    for key, expected in doc.scope.items():
        if key in {"cluster_id", "namespace"}:
            continue  # Authorization is a hard filter, not a ranking signal.
        actual = scope.get(key) or facts.get(key)
        if actual is None:
            return "unknown", warnings + [
                f"Current {key} is unknown; verify before using specifics."
            ]
        if key == "resource_uid" and actual != expected and doc.source_type == SourceType.INCIDENT:
            warnings.append(
                "Resource identity changed; verify live evidence before using this lesson."
            )
            continue
        if actual != expected:
            return "differs", warnings + [f"Current {key} differs. Historical hypothesis only."]
    if doc.source_type == SourceType.INCIDENT:
        current_hash = facts.get("config_hash")
        if not current_hash:
            return "unknown", warnings + ["Current relevant configuration is not yet known."]
        if current_hash not in {doc.before.get("config_hash"), doc.after.get("config_hash")}:
            return "differs", warnings + [
                "Configuration changed; do not reuse old paths or actions."
            ]
    return "matches", warnings


def age_factor(doc: KnowledgeDocument) -> float:
    """A weak ranking hint, never an expiry rule. Half the penalty at 180 days."""
    if doc.source_type != SourceType.INCIDENT:
        return 1.0
    days = max(0.0, (now() - (doc.observed_at or doc.updated_at)).total_seconds() / 86400)
    return 0.9 + 0.1 * (0.5 ** (days / 180))


@dataclass(frozen=True)
class Snapshot:
    chunks: tuple[Chunk, ...]
    bm25: Any
    documents: dict[str, KnowledgeDocument]


class Knowledge:
    def __init__(
        self, repo: Repository, store, trace: Trace, embeddings=None, reranker=None, vectors=None
    ):
        self.repo, self.store, self.trace = repo, store, trace
        self.embeddings, self.reranker = embeddings, reranker
        self.embedding_model = getattr(embeddings, "model", "disabled")
        self.vectors = vectors or VectorIndex(
            AsyncQdrantClient(location=":memory:"), self.embedding_model
        )
        self.snapshot = Snapshot((), None, {})
        self.lock = asyncio.Lock()
        self.disabled: set[str] = set()

    async def _save_source(self, doc: KnowledgeDocument):
        # The BaseStore is durable wiki storage; indexing is a separate explicit step.
        namespace = (
            "wiki",
            doc.source_type.value,
            doc.scope.get("cluster_id", "generic"),
            doc.scope.get("namespace", "generic"),
        )
        await self.store.aput(
            namespace, f"{doc.document_id}@{doc.source_version}", doc.model_dump(mode="json")
        )
        await self.repo.put("knowledge", doc.document_id, doc.model_dump(mode="json"))

    async def ingest_runbooks(self, directory: Path):
        async with self.lock:
            seen = set()
            paths = await asyncio.to_thread(lambda: sorted(directory.glob("*.md")))
            for path in paths:
                text = await asyncio.to_thread(path.read_text)
                parts = text.split("---", 2)
                if len(parts) != 3 or parts[0].strip():
                    raise ValueError(f"Missing YAML front matter: {path.name}")
                meta = yaml.safe_load(parts[1])
                identity = meta["document_id"]
                if identity in seen:
                    raise ValueError(f"Duplicate document_id: {identity}")
                seen.add(identity)
                source_hash = digest(text)
                previous = await self.repo.get("knowledge", identity)
                if (
                    previous
                    and previous["source_hash"] == source_hash
                    and previous["lifecycle"] == "active"
                ):
                    continue
                self.disabled.add(identity)
                doc = KnowledgeDocument(
                    document_id=identity,
                    title=meta["title"],
                    source_type=SourceType.RUNBOOK,
                    source_uri=f"runbooks/{path.name}",
                    source_version=source_hash[:16],
                    source_hash=source_hash,
                    text=parts[2].strip(),
                    owner=meta["owner"],
                    review="human_reviewed",
                    updated_at=meta["updated_at"],
                    last_reviewed_at=meta["last_reviewed_at"],
                    expires_at=meta.get("expires_at"),
                    expiry_policy="explicit" if meta.get("expires_at") else "none",
                    scope=meta.get("applies_to", {}),
                    supersedes=meta.get("supersedes"),
                    retracts=meta.get("retracts"),
                )
                await self._save_source(doc)
            for raw in await self.repo.all("knowledge"):
                if raw["source_type"] == "runbook" and raw["document_id"] not in seen:
                    self.disabled.add(raw["document_id"])
                    await self._save_source(
                        KnowledgeDocument.model_validate(raw).model_copy(
                            update={"lifecycle": "retracted"}
                        )
                    )
            await self._rebuild()

    async def ingest_incident(self, record: IncidentRecord):
        if record.outcome.status != "resolved" or record.proposal.state != "applied":
            raise ValueError("Only a verified, approved recovery can become a lesson")
        known = {obs.id for obs in record.evidence if obs.success}
        if not record.outcome.observation_ids or not set(record.outcome.observation_ids) <= known:
            raise ValueError("Recovery needs fresh recorded observations")
        if any(not set(f.observation_ids) <= known for f in record.diagnosis.findings):
            raise ValueError("Incident findings must resolve to observations")
        text = (
            f"# Incident {record.id}\n\n## Symptoms and cause\n{record.diagnosis.root_cause}\n\n"
            f"## Action\nChanged readiness path from {record.proposal.old_path} "
            f"to {record.proposal.new_path}.\n\n## Verification\n{record.outcome.message}\n\n"
            f"## Limits\nThis is one verified recovery, not a universal instruction.\n"
            f"Evidence: {', '.join(record.outcome.observation_ids)}"
        )
        doc = KnowledgeDocument(
            document_id=f"incident-{record.id}",
            title=record.diagnosis.root_cause[:120],
            source_type=SourceType.INCIDENT,
            source_uri=f"incident://{record.id}",
            source_version=digest(text)[:16],
            source_hash=digest(text),
            text=redact(text),
            review="agent_verified",
            updated_at=record.verified_at,
            observed_at=record.observed_at,
            expires_at=None,
            generated_by_agent=True,
            scope={
                "cluster_id": record.cluster_id,
                "namespace": record.namespace,
                "resource_uid": record.before.get("uid", record.target.uid),
                "resource_kind": record.target.kind,
                "resource_name": record.target.name,
            },
            before=record.before,
            after=record.after,
            evidence_ids=[obs.id for obs in record.evidence],
        )
        async with self.lock:
            previous = await self.repo.get("knowledge", doc.document_id)
            if previous and previous["source_hash"] == doc.source_hash:
                return
            await self._save_source(doc)
            await self._rebuild()

    async def _rebuild(self):
        docs = []
        for raw in await self.repo.all("knowledge"):
            doc = KnowledgeDocument.model_validate(raw)
            # One-time migration of the previous application's automatic seven-day rule.
            # Explicit operator expiry in the new schema remains authoritative.
            if (
                "expiry_policy" not in raw
                and doc.source_type == SourceType.INCIDENT
                and doc.generated_by_agent
                and doc.expires_at == doc.updated_at + timedelta(days=7)
            ):
                doc.expires_at = None
                await self._save_source(doc)
            docs.append(doc)
        replacements = {
            key
            for d in docs
            if d.lifecycle == "active"
            for key in (d.supersedes, d.retracts)
            if key
        }
        active = [
            d
            for d in docs
            if d.lifecycle == "active"
            and not (
                d.document_id in replacements
                or f"{d.document_id}@{d.source_version}" in replacements
            )
            and (not d.expires_at or d.expires_at > now())
        ]
        chunks, vectors = [], {}
        completed = set()
        for doc in active:
            try:
                doc.indexed_at, doc.index_status = now(), "ready"
                doc_chunks = split_document(doc)
                embedding_failed = False
                for chunk in doc_chunks:
                    cached = None
                    try:
                        cached = await self.vectors.cached_embedding(chunk.chunk_hash)
                    except Exception as exc:
                        await self.trace.record(
                            "retrieval_degraded", stage="vector_cache", error=type(exc).__name__
                        )
                    if cached:
                        vectors[chunk.id] = cached
                    elif self.embeddings and not embedding_failed:
                        try:
                            vector = (await self.embeddings.aembed_documents([chunk.text]))[0]
                            vectors[chunk.id] = vector
                        except Exception as exc:
                            embedding_failed = True
                            await self.trace.record(
                                "retrieval_degraded",
                                stage="index_embeddings",
                                error=type(exc).__name__,
                            )
                chunks.extend(doc_chunks)
                doc.index_status, doc.indexed_at = "ready", now()
                completed.add(doc.document_id)
                await self._save_source(doc)
            except Exception as exc:
                doc.index_status = "failed"
                self.disabled.add(doc.document_id)
                await self._save_source(doc)
                await self.trace.record(
                    "index_failed", document_id=doc.document_id, error=type(exc).__name__
                )
                # A new source with unavailable embeddings remains pending, never silently current.
        disabled = self.disabled - completed
        usable = tuple(c for c in chunks if c.document_id not in disabled)
        bm25 = BM25Okapi([words(c.text) for c in usable]) if usable else None
        try:
            await self.vectors.put_chunks(usable, vectors)
        except Exception as exc:
            await self.trace.record(
                "retrieval_degraded", stage="vector_publish", error=type(exc).__name__
            )
        self.snapshot = Snapshot(usable, bm25, {d.document_id: d for d in active})
        self.disabled = disabled
        await self.trace.record("index_published", chunks=len(usable), failed=sorted(self.disabled))

    async def restore(self):
        async with self.lock:
            await self._rebuild()

    async def search(
        self, query: str, scope: dict[str, str], facts: dict, mode="rerank"
    ) -> list[KnowledgeHit]:
        started = monotonic()
        with self.trace.observe(
            "knowledge_retrieval", as_type="retriever", input={"query": query, "mode": mode}
        ) as observation:
            hits = await self._search(query, scope, facts, mode)
            if observation:
                observation.update(output=redact([h.model_dump(mode="json") for h in hits]))
            await self.trace.metric("retrieval_latency_ms", (monotonic() - started) * 1000)
            return hits

    async def _search(
        self, query: str, scope: dict[str, str], facts: dict, mode="rerank"
    ) -> list[KnowledgeHit]:
        started = monotonic()
        snapshot = self.snapshot  # One immutable index generation per request.
        eligible = []
        for index, chunk in enumerate(snapshot.chunks):
            doc = snapshot.documents[chunk.document_id]
            if doc.document_id in self.disabled or doc.lifecycle != "active":
                continue
            if doc.expires_at and doc.expires_at <= now():
                continue
            if any(
                doc.scope.get(k) not in {None, v}
                for k, v in scope.items()
                if k in {"cluster_id", "namespace"}
            ):
                continue
            if doc.source_type == SourceType.INCIDENT:
                if doc.scope.get("resource_name") and doc.scope.get("resource_kind"):
                    if any(
                        doc.scope[k] != scope.get(k) for k in ("resource_kind", "resource_name")
                    ):
                        continue
                elif doc.scope.get("resource_uid") != scope.get("resource_uid"):
                    continue  # Legacy records without logical identity remain conservative.
            eligible.append(index)
        if not eligible:
            return []
        scores = snapshot.bm25.get_scores(words(query))
        lexical = sorted(eligible, key=lambda i: scores[i], reverse=True)[:5]
        rankings = [lexical]
        if self.embeddings and mode != "bm25":
            try:
                query_vector = await self.embeddings.aembed_query(query)
                by_id = {snapshot.chunks[i].id: i for i in eligible}
                dense = await self.vectors.search(query_vector, list(by_id))
                rankings.append([by_id[identity] for identity, _ in dense if identity in by_id])
            except Exception as exc:
                await self.trace.record(
                    "retrieval_degraded", stage="embeddings", error=type(exc).__name__
                )
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking):
                fused[index] = fused.get(index, 0) + 1 / (60 + rank + 1)
        for index in fused:
            fused[index] *= age_factor(snapshot.documents[snapshot.chunks[index].document_id])
        candidates = sorted(fused, key=fused.get, reverse=True)[:8]
        rerank_scores = {}
        if self.reranker and mode == "rerank":
            try:
                from flashrank import RerankRequest

                ranked = await asyncio.to_thread(
                    self.reranker.rerank,
                    RerankRequest(
                        query=query,
                        passages=[{"id": i, "text": snapshot.chunks[i].text} for i in candidates],
                    ),
                )
                candidates = [int(item["id"]) for item in ranked]
                rerank_scores = {int(item["id"]): float(item["score"]) for item in ranked}
                candidates.sort(
                    key=lambda i: (
                        rerank_scores[i]
                        * age_factor(snapshot.documents[snapshot.chunks[i].document_id])
                    ),
                    reverse=True,
                )
            except Exception as exc:
                await self.trace.record(
                    "retrieval_degraded", stage="reranker", error=type(exc).__name__
                )
        hits, incidents = [], set()
        for index in candidates:
            chunk = snapshot.chunks[index]
            if chunk.source_type == SourceType.INCIDENT:
                if chunk.document_id in incidents:
                    continue
                incidents.add(chunk.document_id)
            status, warnings = applicability(snapshot.documents[chunk.document_id], scope, facts)
            hits.append(
                KnowledgeHit(
                    chunk=chunk,
                    applicability=status,
                    warnings=warnings,
                    score=rerank_scores.get(index, fused[index]),
                )
            )
            if len(hits) == 3:
                break
        await self.trace.record(
            "retrieval_completed",
            query=query,
            candidates=[snapshot.chunks[i].id for i in candidates],
            selected=[h.model_dump(mode="json") for h in hits],
            mode=mode,
            rerank_scores=rerank_scores,
            latency=monotonic() - started,
        )
        return hits

    async def semantic_hint(self, query: str, scope: dict[str, str], facts: dict, threshold=0.90):
        if not self.embeddings:
            return None
        vector = await self.embeddings.aembed_query(query)
        allowed = {}
        for cached in (await self.repo.all("incident_cache"))[:100]:
            if datetime.fromisoformat(cached["expires_at"]) <= now() or cached["scope"] != scope:
                continue
            doc = self.snapshot.documents.get(cached["document_id"])
            if (
                not doc
                or doc.document_id in self.disabled
                or doc.source_version != cached["source_version"]
            ):
                continue
            if doc.expires_at and doc.expires_at <= now():
                continue
            status, _ = applicability(doc, scope, facts)
            if status != "matches":
                continue
            allowed[cached["document_id"]] = doc
        matches = await self.vectors.search_hints(vector, list(allowed), threshold)
        if matches:
            identity, score = matches[0]
            doc = allowed[identity]
            return {
                "document_id": doc.document_id,
                "source_version": doc.source_version,
                "hint": doc.text[:1500],
                "similarity": score,
                "instruction": "Historical lead only. Collect fresh evidence and approval.",
            }
        return None
