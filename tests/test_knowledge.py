from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from langgraph.store.sqlite import AsyncSqliteStore

from kube_agent.knowledge import Knowledge, applicability, digest, split_document
from kube_agent.models import KnowledgeDocument, SourceType, now
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace


def document(**changes):
    data = dict(
        document_id="guide",
        title="Readiness",
        source_type=SourceType.RUNBOOK,
        source_uri="runbooks/guide.md",
        source_version="v1",
        source_hash="hash",
        text="# Probe\n\nRead pod events and probe paths.",
        review="human_reviewed",
        updated_at=now(),
        last_reviewed_at=now(),
    )
    return KnowledgeDocument(**(data | changes))


def source(path, text="Check pod events and readiness probes.", date="2026-11-30"):
    path.write_text(
        f'---\ndocument_id: guide\ntitle: Readiness\nowner: test\nupdated_at: "{date}T00:00:00Z"\nlast_reviewed_at: "2026-11-30T00:00:00Z"\n---\n# Probe\n\n{text}'
    )


@pytest.fixture
async def knowledge(tmp_path):
    repo = await Repository.open(tmp_path / "app.sqlite")
    async with AsyncSqliteStore.from_conn_string(str(tmp_path / "wiki.sqlite")) as store:
        await store.setup()
        embeddings = AsyncMock()
        embeddings.model = "test-model"
        embeddings.aembed_query.return_value = [1.0, 0.0]
        embeddings.aembed_documents.return_value = [[1.0, 0.0]]
        engine = Knowledge(repo, store, Trace(tmp_path / "trace.jsonl"), embeddings)
        yield engine, tmp_path
        await engine.vectors.client.close()
    await repo.close()


async def test_incremental_metadata_edit_and_deletion(knowledge):
    engine, directory = knowledge
    source(directory / "guide.md")
    await engine.ingest_runbooks(directory)
    calls = engine.embeddings.aembed_documents.call_count
    version = engine.snapshot.chunks[0].source_version
    await engine.ingest_runbooks(directory)
    assert engine.embeddings.aembed_documents.call_count == calls
    source(directory / "guide.md", date="2026-11-29")
    await engine.ingest_runbooks(directory)
    assert engine.embeddings.aembed_documents.call_count == calls
    assert engine.snapshot.chunks[0].source_version != version
    source(directory / "guide.md", text="A new paragraph about a different listener.")
    await engine.ingest_runbooks(directory)
    assert engine.embeddings.aembed_documents.call_count == calls + 1
    (directory / "guide.md").unlink()
    await engine.ingest_runbooks(directory)
    assert not engine.snapshot.chunks
    source(directory / "guide.md", text="A new paragraph about a different listener.")
    await engine.ingest_runbooks(directory)
    assert engine.snapshot.chunks  # Restoring identical content reactivates a removed source.


async def test_scope_expiry_and_provenance(knowledge):
    engine, _ = knowledge
    docs = [
        document(),
        document(document_id="private", scope={"cluster_id": "other"}),
        document(document_id="expired", expires_at=now() - timedelta(seconds=1)),
    ]
    for doc in docs:
        await engine._save_source(doc)
    await engine.restore()
    hits = await engine.search("readiness", {"cluster_id": "mine", "namespace": "demo"}, {})
    assert hits
    assert {h.chunk.document_id for h in hits} == {"guide"}
    assert hits[0].chunk.metadata["source_uri"] == "runbooks/guide.md"
    assert hits[0].chunk.metadata["last_reviewed_at"]


def test_config_change_is_not_just_generation():
    doc = document(
        source_type=SourceType.INCIDENT, review="agent_verified", before={"config_hash": "old"}
    )
    status, warnings = applicability(doc, {}, {"config_hash": "new", "generation": 1})
    assert status == "differs" and warnings


def test_chunk_size_and_metadata():
    doc = document(text="# Heading\n\n" + "pod readiness checks are useful. " * 1000)
    chunks = split_document(doc)
    assert len(chunks) > 1
    assert all(c.heading_path == "Heading" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].chunk_hash == digest(chunks[0].text)


async def test_superseded_source_is_not_returned(knowledge):
    engine, _ = knowledge
    await engine._save_source(document())
    await engine._save_source(document(document_id="replacement", supersedes="guide@v1"))
    await engine.restore()
    assert {c.document_id for c in engine.snapshot.chunks} == {"replacement"}


async def test_retrieval_records_total_milliseconds(knowledge):
    import json

    engine, directory = knowledge
    await engine._save_source(document())
    await engine.restore()
    assert await engine.search("probe events", {}, {})
    events = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
    metric = next(e for e in events if e.get("name") == "retrieval_latency_ms")
    assert metric["value"] > 0
