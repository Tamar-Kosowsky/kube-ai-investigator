"""User feedback is stored first and exported as a separate quality signal."""

import asyncio

from fastapi import HTTPException
from langfuse import Langfuse

from kube_agent.guardrails import redact
from kube_agent.models import BackgroundJob, FeedbackRequest, now


class FeedbackService:
    def __init__(self, repo, jobs, client=None):
        self.repo, self.jobs, self.client = repo, jobs, client
        self.lock = asyncio.Lock()

    async def submit(self, investigation_id, request: FeedbackRequest, *, session_id=None):
        async with self.lock:
            return await self._submit(investigation_id, request, session_id=session_id)

    async def _submit(self, investigation_id, request: FeedbackRequest, *, session_id=None):
        investigation = await self.repo.get("investigations", investigation_id)
        if not investigation or (session_id and investigation.get("session_id") != session_id):
            raise HTTPException(404, "Investigation not found in this session")
        if investigation.get("status") not in {"completed", "failed"}:
            raise HTTPException(409, "Feedback requires a completed or failed diagnosis")
        previous = await self.repo.get("feedback", investigation_id) or {}
        revision = previous.get("revision", 0) + 1
        feedback = {
            "investigation_id": investigation_id,
            "rating": request.rating,
            "value": 1 if request.rating == "up" else 0,
            "comment": redact(request.comment),
            "trace_id": Langfuse.create_trace_id(seed=investigation_id),
            "updated_at": now().isoformat(),
            "revision": revision,
            "delivery": "pending" if self.client else "not_configured",
            "trace_metadata": investigation.get("trace_metadata", {}),
        }
        job = BackgroundJob(
            id=f"feedback:{investigation_id}",
            kind="send_feedback",
            investigation_id=investigation_id,
            revision=revision,
        )
        await self.jobs.enqueue(job, [("feedback", investigation_id, feedback)])
        return feedback

    async def export(self, job):
        feedback = await self.repo.get("feedback", job.investigation_id)
        if not feedback or not self.client:
            return
        trace_metadata = feedback.get("trace_metadata", {})
        self.client.create_score(
            score_id=f"user-feedback-{job.investigation_id}",
            trace_id=feedback["trace_id"],
            name="user_feedback_score",
            data_type="NUMERIC",
            value=feedback["value"],
            comment=feedback["comment"] or "User rated the diagnosis helpfulness.",
            environment=trace_metadata.get("environment"),
            metadata={
                "source": "user",
                "revision": feedback["revision"],
                **trace_metadata,
            },
        )
        await asyncio.to_thread(self.client.flush)
        await self.repo.merge(
            "feedback",
            job.investigation_id,
            {"delivery": "submitted"},
            expected={"revision": feedback["revision"]},
        )
