"""One local worker; SQLite is the durable queue, Event is only a wake-up hint."""

import asyncio
from datetime import timedelta

from kube_agent.models import BackgroundJob, now


class JobQueue:
    def __init__(self, repo):
        self.repo = repo
        self.wake = asyncio.Event()

    async def release(self, identity):
        raw = await self.repo.get("jobs", identity)
        if raw and raw["status"] == "held":
            await self.repo.put("jobs", identity, raw | {"status": "pending"})
            self.wake.set()

    async def enqueue(self, job, records=()):
        await self.repo.put_many([*records, ("jobs", job.id, job.model_dump(mode="json"))])
        if job.status == "pending":
            self.wake.set()


class BackgroundWorker:
    def __init__(self, queue, handlers, trace, *, poll_seconds=1.0, timeout=90.0):
        self.queue, self.handlers, self.trace = queue, handlers, trace
        self.poll_seconds, self.timeout = poll_seconds, timeout
        self.task = None

    async def start(self):
        # Only idempotent indexing and score submission use this queue. Never Kubernetes writes.
        for raw in await self.queue.repo.all("jobs"):
            if raw["status"] in {"running", "held"}:
                await self.queue.repo.put("jobs", raw["id"], raw | {"status": "pending"})
        self.task = asyncio.create_task(self.run(), name="knowledge-and-feedback-worker")

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    async def run_once(self):
        jobs = [BackgroundJob.model_validate(raw) for raw in await self.queue.repo.all("jobs")]
        eligible = [
            job for job in reversed(jobs) if job.status == "pending" and job.available_at <= now()
        ]
        if not eligible:
            return False
        job = eligible[0]
        job.status, job.attempts = "running", job.attempts + 1
        await self.queue.repo.put("jobs", job.id, job.model_dump(mode="json"))
        try:
            with self.trace.observe(
                "background_job",
                investigation_id=job.investigation_id,
                metadata={"job_id": job.id, "kind": job.kind},
            ):
                async with asyncio.timeout(self.timeout):
                    await self.handlers[job.kind](job)
            job.status, job.last_error = "done", None
        except asyncio.CancelledError:
            raise  # Persisted running jobs are retried after restart.
        except Exception as exc:
            job.last_error = type(exc).__name__
            job.status = "failed" if job.attempts >= 3 else "pending"
            job.available_at = now() + timedelta(seconds=2**job.attempts)
            await self.trace.record(
                "background_job_error",
                job_id=job.id,
                job_kind=job.kind,
                error=job.last_error,
                attempts=job.attempts,
            )
        # A newer feedback revision must remain pending after an older export finishes.
        await self.queue.repo.merge(
            "jobs",
            job.id,
            job.model_dump(mode="json"),
            expected={"revision": job.revision, "status": "running", "attempts": job.attempts},
        )
        await self.trace.record("background_job_finished", job_id=job.id, status=job.status)
        return True

    async def run(self):
        while True:
            self.queue.wake.clear()
            try:
                if await self.run_once():
                    continue
            except Exception as exc:
                await self.trace.record("background_worker_error", error=type(exc).__name__)
            try:
                await asyncio.wait_for(self.queue.wake.wait(), timeout=self.poll_seconds)
            except TimeoutError:
                pass
