import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from kube_agent.feedback import FeedbackService
from kube_agent.jobs import BackgroundWorker, JobQueue
from kube_agent.models import BackgroundJob, FeedbackRequest, now
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace


@pytest.fixture
async def queue(tmp_path):
    repo = await Repository.open(tmp_path / "jobs.sqlite")
    yield JobQueue(repo), Trace(tmp_path / "jobs.jsonl")
    await repo.close()


async def test_record_and_job_are_atomic(queue):
    jobs, _ = queue
    with pytest.raises(TypeError):
        await jobs.repo.put_many(
            [("incidents", "one", {"ok": True}), ("jobs", "one", {"bad": object()})]
        )
    assert await jobs.repo.get("incidents", "one") is None
    assert await jobs.repo.get("jobs", "one") is None


async def test_held_job_waits_for_result_and_retries(queue):
    jobs, trace = queue
    job = BackgroundJob(id="one", kind="index_incident", investigation_id="inv", status="held")
    handler = AsyncMock(side_effect=[RuntimeError("temporary"), None])
    worker = BackgroundWorker(jobs, {"index_incident": handler}, trace)
    await jobs.enqueue(job)
    assert not await worker.run_once()
    handler.assert_not_awaited()
    await jobs.release(job.id)
    assert await worker.run_once()
    raw = await jobs.repo.get("jobs", job.id)
    assert raw["status"] == "pending" and raw["attempts"] == 1
    await jobs.repo.put(
        "jobs", job.id, raw | {"available_at": (now() - timedelta(seconds=1)).isoformat()}
    )
    assert await worker.run_once()
    assert (await jobs.repo.get("jobs", job.id))["status"] == "done"
    assert handler.await_count == 2


async def test_job_stops_after_three_errors(queue):
    jobs, trace = queue
    handler = AsyncMock(side_effect=RuntimeError("unavailable"))
    worker = BackgroundWorker(jobs, {"index_incident": handler}, trace)
    job = BackgroundJob(id="one", kind="index_incident", investigation_id="inv")
    await jobs.enqueue(job)
    for _ in range(3):
        assert await worker.run_once()
        raw = await jobs.repo.get("jobs", job.id)
        await jobs.repo.put(
            "jobs", job.id, raw | {"available_at": (now() - timedelta(seconds=1)).isoformat()}
        )
    assert (await jobs.repo.get("jobs", job.id))["status"] == "failed"
    assert not await worker.run_once()
    assert handler.await_count == 3


async def test_running_job_survives_worker_and_repository_restart(tmp_path):
    path = tmp_path / "restart.sqlite"
    repo = await Repository.open(path)
    jobs = JobQueue(repo)
    trace = Trace(tmp_path / "trace.jsonl")
    started = asyncio.Event()

    async def blocked(job):
        started.set()
        await asyncio.Event().wait()

    await jobs.enqueue(BackgroundJob(id="one", kind="index_incident", investigation_id="inv"))
    first = BackgroundWorker(jobs, {"index_incident": blocked}, trace, poll_seconds=0.01)
    await first.start()
    await asyncio.wait_for(started.wait(), 1)
    await first.stop()
    assert (await repo.get("jobs", "one"))["status"] == "running"
    await repo.close()
    repo = await Repository.open(path)
    handler = AsyncMock()
    second = BackgroundWorker(JobQueue(repo), {"index_incident": handler}, trace, poll_seconds=0.01)
    try:
        await second.start()
        await second.stop()
        assert (await repo.get("jobs", "one"))["status"] == "pending"
        assert await second.run_once()
        assert (await repo.get("jobs", "one"))["status"] == "done"
        handler.assert_awaited_once()
    finally:
        await second.stop()
        await repo.close()


async def test_feedback_is_local_first_and_exports_one_stable_score(queue):
    jobs, trace = queue
    client = Mock()
    service = FeedbackService(jobs.repo, jobs, client)
    await jobs.repo.put("investigations", "inv", {"status": "completed", "session_id": "s"})
    first = await service.submit("inv", FeedbackRequest(rating="up"), session_id="s")
    assert first["delivery"] == "pending"
    client.create_score.assert_not_called()
    worker = BackgroundWorker(jobs, {"send_feedback": service.export}, trace)
    await worker.run_once()
    first_id = client.create_score.call_args.kwargs["score_id"]
    await service.submit(
        "inv", FeedbackRequest(rating="down", comment="Wrong cause"), session_id="s"
    )
    await worker.run_once()
    assert client.create_score.call_args.kwargs["score_id"] == first_id
    assert client.create_score.call_args.kwargs["value"] == 0
    assert (await jobs.repo.get("feedback", "inv"))["delivery"] == "submitted"
    assert await jobs.repo.all("incidents") == []


async def test_feedback_rejects_wrong_session_and_active_investigation(queue):
    jobs, _ = queue
    service = FeedbackService(jobs.repo, jobs)
    await jobs.repo.put("investigations", "inv", {"status": "completed", "session_id": "a"})
    with pytest.raises(HTTPException) as exc:
        await service.submit("inv", FeedbackRequest(rating="down"), session_id="b")
    assert exc.value.status_code == 404
    await jobs.repo.put("investigations", "inv", {"status": "paused", "session_id": "a"})
    with pytest.raises(HTTPException) as exc:
        await service.submit("inv", FeedbackRequest(rating="up"), session_id="a")
    assert exc.value.status_code == 409
    assert await jobs.repo.all("feedback") == []


async def test_new_feedback_during_export_is_not_lost(queue):
    import threading

    jobs, trace = queue
    started, release = threading.Event(), threading.Event()

    def slow_flush():
        started.set()
        assert release.wait(3)

    client = Mock()
    client.flush.side_effect = slow_flush
    service = FeedbackService(jobs.repo, jobs, client)
    await jobs.repo.put("investigations", "inv", {"status": "completed", "session_id": "s"})
    await service.submit("inv", FeedbackRequest(rating="up"))
    worker = BackgroundWorker(jobs, {"send_feedback": service.export}, trace)
    task = asyncio.create_task(worker.run_once())
    try:
        assert await asyncio.to_thread(started.wait, 2)
        await service.submit("inv", FeedbackRequest(rating="down"))
        release.set()
        await asyncio.wait_for(task, 2)
        latest = await jobs.repo.get("jobs", "feedback:inv")
        assert latest["status"] == "pending" and latest["revision"] == 2
        assert (await jobs.repo.get("feedback", "inv"))["delivery"] == "pending"
        await worker.run_once()
        assert client.create_score.call_args.kwargs["value"] == 0
        assert (await jobs.repo.get("jobs", "feedback:inv"))["status"] == "done"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
