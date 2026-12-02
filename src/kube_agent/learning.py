"""Index a verified incident after the user-facing result is available."""

from datetime import timedelta

from kube_agent.models import IncidentRecord, now


class IncidentIndexer:
    def __init__(self, repo, knowledge, trace):
        self.repo, self.knowledge, self.trace = repo, knowledge, trace

    async def __call__(self, job):
        raw = await self.repo.get("incidents", job.investigation_id)
        if not raw:
            raise ValueError("Incident is missing")
        record = IncidentRecord.model_validate(
            {k: v for k, v in raw.items() if k not in {"index_status", "question"}}
        )
        await self.knowledge.ingest_incident(record)
        if self.knowledge.embeddings:
            vector = await self.knowledge.embeddings.aembed_query(
                raw.get("question", record.diagnosis.root_cause)
            )
            doc_id = f"incident-{record.id}"
            doc = self.knowledge.snapshot.documents[doc_id]
            scope = {
                "cluster_id": record.cluster_id,
                "namespace": record.namespace,
                "resource_uid": record.target.uid,
                "resource_kind": record.target.kind,
                "resource_name": record.target.name,
            }
            await self.repo.put(
                "incident_cache",
                record.id,
                {
                    "scope": scope,
                    "document_id": doc_id,
                    "source_version": doc.source_version,
                    "expires_at": (now() + timedelta(hours=1)).isoformat(),
                },
            )
            await self.knowledge.vectors.put_hint(doc_id, vector)
            for old in (await self.repo.all("incident_cache"))[100:]:
                await self.knowledge.vectors.delete_hint(old["document_id"])
                await self.repo.delete(
                    "incident_cache", old["document_id"].removeprefix("incident-")
                )
        await self.repo.put("incidents", record.id, raw | {"index_status": "ready"})
        await self.repo.merge(
            "investigations", record.id, {"learning": {"status": "ready", "job_id": job.id}}
        )
        await self.trace.record("incident_indexed", incident_id=record.id)
