from datetime import timedelta

import pytest
from test_knowledge import document
from test_knowledge import knowledge as knowledge

from kube_agent.models import (
    Diagnosis,
    Finding,
    IncidentRecord,
    Observation,
    Proposal,
    RemediationOutcome,
    Target,
    now,
)


def incident():
    observation = Observation(tool="get_deployment", tool_call_id="fresh", data={"ready": True})
    proposal = Proposal(
        deployment="checkout",
        uid="deploy-uid",
        resource_version="1",
        expires_at=now() + timedelta(minutes=5),
        state="applied",
    )
    return IncidentRecord(
        id="test-incident",
        target=Target(kind="deployment", name="checkout", uid="deploy-uid"),
        cluster_id="mine",
        namespace="demo",
        observed_at=now(),
        verified_at=now(),
        diagnosis=Diagnosis(
            status="fault_found",
            category="readiness",
            root_cause="Wrong probe path",
            recommended_action="Correct the path",
            findings=[Finding(claim="Probe fixed", observation_ids=[observation.id])],
        ),
        proposal=proposal,
        outcome=RemediationOutcome(
            status="resolved",
            message="Fresh readiness is healthy",
            observation_ids=[observation.id],
        ),
        before={"config_hash": "before", "metadata": {"generation": 1}},
        after={"config_hash": "after", "metadata": {"generation": 2}},
        evidence=[observation],
    )


@pytest.mark.usefixtures("knowledge")
class TestLearning:
    async def test_verified_record_is_idempotent_and_searchable(self, knowledge):
        engine, _ = knowledge
        record = incident()
        await engine.ingest_incident(record)
        calls = engine.embeddings.aembed_documents.call_count
        await engine.ingest_incident(record)
        assert engine.embeddings.aembed_documents.call_count == calls
        hits = await engine.search(
            "probe path",
            {
                "cluster_id": "mine",
                "namespace": "demo",
                "resource_uid": "deploy-uid",
                "resource_name": "checkout",
                "resource_kind": "deployment",
            },
            {"config_hash": "after"},
        )
        assert len(hits) == 1
        assert hits[0].applicability == "matches"
        assert hits[0].chunk.metadata["deployment_generation_before"] == 1
        assert hits[0].chunk.metadata["indexed_at"]
        stored = await engine.store.aget(
            ("wiki", "incident", "mine", "demo"),
            f"{hits[0].chunk.document_id}@{hits[0].chunk.source_version}",
        )
        assert stored.value["generated_by_agent"] is True

    async def test_unresolved_or_missing_evidence_is_not_learned(self, knowledge):
        engine, _ = knowledge
        record = incident()
        record.outcome.status = "not_resolved"
        with pytest.raises(ValueError, match="verified"):
            await engine.ingest_incident(record)
        record.outcome.status = "resolved"
        record.outcome.observation_ids = ["invented"]
        with pytest.raises(ValueError, match="recorded"):
            await engine.ingest_incident(record)

    async def test_cache_checks_scope_version_and_current_configuration(self, knowledge):
        engine, _ = knowledge
        record = incident()
        await engine.ingest_incident(record)
        doc = engine.snapshot.documents["incident-test-incident"]
        scope = {
            "cluster_id": "mine",
            "namespace": "demo",
            "resource_uid": "deploy-uid",
            "resource_name": "checkout",
            "resource_kind": "deployment",
        }
        await engine.repo.put(
            "incident_cache",
            record.id,
            {
                "scope": scope,
                "document_id": doc.document_id,
                "source_version": doc.source_version,
                "expires_at": (now() + timedelta(hours=1)).isoformat(),
            },
        )
        await engine.vectors.put_hint(doc.document_id, [1.0, 0.0])
        assert await engine.semantic_hint("probe", scope, {"config_hash": "before"})
        assert not await engine.semantic_hint("probe", scope, {"config_hash": "changed"})
        assert not await engine.semantic_hint(
            "probe", scope | {"namespace": "other"}, {"config_hash": "before"}
        )
        doc.lifecycle = "retracted"
        await engine._save_source(doc)
        await engine.restore()
        assert not await engine.semantic_hint("probe", scope, {"config_hash": "before"})

    async def test_new_version_failure_never_serves_old_current_chunks(
        self, knowledge, monkeypatch
    ):
        engine, directory = knowledge
        from test_knowledge import source

        path = directory / "guide.md"
        source(path)
        await engine.ingest_runbooks(directory)
        source(path, text="Changed source that cannot be indexed")

        def fail(_):
            raise RuntimeError("split failed")

        monkeypatch.setattr("kube_agent.knowledge.split_document", fail)
        await engine.ingest_runbooks(directory)
        assert not await engine.search("probe", {}, {})

    async def test_embedding_failure_retains_bm25_fallback(self, knowledge):
        engine, _ = knowledge
        engine.embeddings.aembed_query.side_effect = RuntimeError("provider offline")
        engine.embeddings.aembed_documents.side_effect = RuntimeError("provider offline")
        await engine._save_source(document())
        await engine.restore()
        assert await engine.search("pod events", {}, {})
