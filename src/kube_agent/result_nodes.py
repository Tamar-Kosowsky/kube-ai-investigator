"""Final responses and durable background incident jobs."""

from kube_agent.models import (
    BackgroundJob,
    Diagnosis,
    IncidentRecord,
    Proposal,
    RemediationOutcome,
    Target,
    now,
)


class ResultNodes:
    def __init__(self, runtime):
        self.runtime = runtime

    async def finalize(self, state):
        runtime = self.runtime
        result = {
            "diagnosis": state["diagnosis"],
            "outcome": state.get("outcome"),
            "proposal": state.get("proposal"),
            "evidence": [o.model_dump(mode="json") for o in runtime.observations],
            "learning": {"status": "queued", "job_id": state["learning_job_id"]}
            if state.get("learning_job_id")
            else None,
        }
        current = await runtime.repo.get("investigations", runtime.investigation_id) or {}
        await runtime.repo.put(
            "investigations", runtime.investigation_id, current | result | {"status": "completed"}
        )
        # Release expensive indexing after queuing the answer for streaming; the job is durable.
        await runtime.emit("result", result)
        if state.get("learning_job_id"):
            if runtime.jobs:
                await runtime.jobs.release(state["learning_job_id"])
            else:
                job = await runtime.repo.get("jobs", state["learning_job_id"])
                await runtime.repo.put("jobs", job["id"], job | {"status": "pending"})
        return {}

    async def enqueue_incident_summary(self, state):
        runtime = self.runtime
        if (
            not state.get("outcome")
            or state["outcome"]["status"] != "resolved"
            or state["proposal"]["state"] != "applied"
        ):
            return {}
        record = IncidentRecord(
            id=runtime.investigation_id,
            diagnosis=Diagnosis.model_validate(state["diagnosis"]),
            target=Target.model_validate(runtime.target),
            cluster_id=runtime.settings.cluster_id,
            namespace=runtime.settings.namespace,
            observed_at=runtime.observations[0].observed_at,
            verified_at=now(),
            proposal=Proposal.model_validate(state["proposal"]),
            outcome=RemediationOutcome.model_validate(state["outcome"]),
            before=state["before"],
            after=runtime.facts.get("deployment", {})
            | {"config_hash": runtime.facts.get("config_hash")},
            evidence=runtime.observations,
        )
        job = BackgroundJob(
            id=f"incident:{record.id}",
            kind="index_incident",
            investigation_id=record.id,
            status="held",
        )
        await runtime.repo.put_many(
            [
                (
                    "incidents",
                    record.id,
                    record.model_dump(mode="json")
                    | {"index_status": "pending", "question": state["question"]},
                ),
                ("jobs", job.id, job.model_dump(mode="json")),
            ]
        )
        return {"learning_job_id": job.id}
