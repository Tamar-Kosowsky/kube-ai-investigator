from datetime import timedelta

import pytest
from test_incident_learning import incident
from test_knowledge import document
from test_knowledge import knowledge as knowledge

from kube_agent.knowledge import age_factor
from kube_agent.models import now


async def test_old_incident_survives_cleanup_and_resource_recreation(knowledge):
    engine, _ = knowledge
    record = incident()
    record.observed_at = now() - timedelta(days=240)
    record.verified_at = record.observed_at + timedelta(minutes=1)
    await engine.ingest_incident(record)
    await engine.repo.put("incidents", record.id, record.model_dump(mode="json"))
    await engine.repo.cleanup()
    assert await engine.repo.get("incidents", record.id)
    hits = await engine.search(
        "probe path",
        {
            "cluster_id": "mine",
            "namespace": "demo",
            "resource_name": "checkout",
            "resource_kind": "deployment",
            "resource_uid": "new-deployment-uid",
        },
        {"config_hash": "before"},
    )
    assert hits and hits[0].applicability == "matches"
    assert hits[0].warnings  # The old object identity remains visible.
    doc = engine.snapshot.documents[hits[0].chunk.document_id]
    assert doc.expires_at is None
    assert 0.9 < age_factor(doc) < 1


async def test_legacy_automatic_expiry_is_removed_but_explicit_expiry_stays(knowledge):
    engine, _ = knowledge
    record = incident()
    await engine.ingest_incident(record)
    doc = engine.snapshot.documents["incident-test-incident"]
    raw = doc.model_dump(mode="json", exclude={"expiry_policy"})
    raw["expires_at"] = (doc.updated_at + timedelta(days=7)).isoformat()
    await engine.repo.put("knowledge", doc.document_id, raw)
    await engine.restore()
    assert engine.snapshot.documents[doc.document_id].expires_at is None
    doc.expiry_policy = "explicit"
    doc.expires_at = now() - timedelta(seconds=1)
    await engine._save_source(doc)
    await engine.restore()
    assert doc.document_id not in engine.snapshot.documents


async def test_qdrant_applies_active_authorized_ids_before_vector_search(knowledge):
    engine, _ = knowledge
    for doc in [document(), document(document_id="other", scope={"namespace": "forbidden"})]:
        await engine._save_source(doc)
    await engine.restore()
    chunk = next(c for c in engine.snapshot.chunks if c.document_id == "guide")
    found = await engine.vectors.search([1.0, 0.0], [chunk.id])
    assert [identity for identity, score in found] == [chunk.id]
    assert found[0][1] == pytest.approx(1.0)
