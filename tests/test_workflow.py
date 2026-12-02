from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from conftest import FakeKube, pod
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from kube_agent.agent import Runtime
from kube_agent.context import Budget
from kube_agent.investigation_nodes import target_candidates
from kube_agent.models import Diagnosis, Finding, Plan, Proposal, Review, now
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace
from kube_agent.workflow import build_workflow


class ScriptedRuntime(Runtime):
    async def structured(self, schema, instruction, payload):
        await self.budget.take("models")
        if schema is Plan:
            return Plan(
                specialists=["workload", "network"],
                hypotheses=["probe or routing"],
                steps=["inspect"],
            )
        findings = [
            Finding(claim=f"Observed {obs.tool}", observation_ids=[obs.id])
            for obs in self.observations
            if obs.success and obs.tool != "search_knowledge"
        ]
        return Review(
            diagnosis=Diagnosis(
                status="fault_found",
                category="readiness",
                root_cause="Probe path /health returns 404; application serves /ready.",
                findings=findings,
                recommended_action="Change probe to /ready.",
            )
        )


async def scripted_investigator(runtime, role, question, extra=""):
    if role == "workload":
        for tool, args in [
            ("get_deployment", {"name": "checkout"}),
            ("list_pods", {}),
            ("get_pod_events", {"pod_name": "checkout-abc"}),
            ("get_pod_logs", {"pod_name": "checkout-abc", "container": "app"}),
        ]:
            await runtime.read(tool, args)
    else:
        await runtime.read("get_service", {"name": "checkout"})
        await runtime.read("get_endpoint_slices", {"service_name": "checkout"})
    return {"findings": [], "uncertainties": []}


@pytest.fixture
async def workflow(settings, tmp_path, emit, monkeypatch):
    monkeypatch.setattr("kube_agent.workflow.investigate", scripted_investigator)
    repo = await Repository.open(tmp_path / "app.sqlite")
    knowledge = AsyncMock()
    knowledge.semantic_hint.return_value = None
    knowledge.embeddings = None
    runtime = ScriptedRuntime(
        settings,
        repo,
        FakeKube(),
        knowledge,
        Trace(tmp_path / "trace.jsonl"),
        emit,
        "investigation",
        {"id": "session"},
        Budget(settings),
    )
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        graph = build_workflow(runtime, saver)
        yield graph, runtime, {"configurable": {"thread_id": "investigation"}}
    await repo.close()


async def start(graph, config):
    return await graph.ainvoke(
        {
            "question": "Why is checkout unhealthy?",
            "target": {"kind": "deployment", "name": "checkout"},
        },
        config,
    )


async def test_real_graph_joins_specialists_and_pauses_before_write(workflow):
    graph, runtime, config = workflow
    result = await start(graph, config)
    assert result["__interrupt__"][0].value["type"] == "approval_required"
    assert "workload_report" in result and "network_report" in result
    assert runtime.kube.writes == 0
    assert "Explicit user approval is required" in result["diagnosis"]["recommended_action"]
    assert runtime.budget.used["models"] == 2  # Exactly one manager after both branches.
    denied = await graph.ainvoke(
        Command(resume={"proposal_id": result["proposal"]["id"], "approved": False}), config
    )
    assert denied["outcome"]["status"] == "rejected"
    assert runtime.kube.writes == 0
    runtime.knowledge.ingest_incident.assert_not_awaited()


async def test_approved_change_gets_fresh_verification_and_learning(workflow):
    graph, runtime, config = workflow
    result = await start(graph, config)
    old_count = len(runtime.observations)
    completed = await graph.ainvoke(
        Command(resume={"proposal_id": result["proposal"]["id"], "approved": True}), config
    )
    assert runtime.kube.writes == 1
    assert completed["outcome"]["status"] == "resolved"
    fresh = {o.id for o in runtime.observations[old_count:]}
    assert set(completed["outcome"]["observation_ids"]) <= fresh
    runtime.knowledge.ingest_incident.assert_not_awaited()
    job = await runtime.repo.get("jobs", completed["learning_job_id"])
    assert job["status"] == "pending"
    incident = await runtime.repo.get("incidents", runtime.investigation_id)
    assert incident["index_status"] == "pending"
    assert incident["outcome"]["status"] == "resolved"


async def test_wrong_approval_id_cannot_write(workflow):
    graph, runtime, config = workflow
    await start(graph, config)
    with pytest.raises(ValueError, match="does not match"):
        await graph.ainvoke(Command(resume={"proposal_id": "forged", "approved": True}), config)
    assert runtime.kube.writes == 0


async def test_expired_approval_cannot_write(workflow):
    graph, runtime, config = workflow
    result = await start(graph, config)
    proposal = result["proposal"] | {"expires_at": (now() - timedelta(seconds=1)).isoformat()}
    await graph.aupdate_state(config, {"proposal": proposal})
    completed = await graph.ainvoke(
        Command(resume={"proposal_id": proposal["id"], "approved": True}), config
    )
    assert completed["outcome"]["status"] == "expired"
    assert runtime.kube.writes == 0


async def test_conflicting_resource_never_overwrites(workflow):
    graph, runtime, config = workflow
    result = await start(graph, config)
    runtime.kube.fixed = True
    completed = await graph.ainvoke(
        Command(resume={"proposal_id": result["proposal"]["id"], "approved": True}), config
    )
    assert completed["outcome"]["status"] == "conflict"
    assert runtime.kube.writes == 0


async def test_multiple_unhealthy_pods_require_clarification(workflow):
    graph, runtime, config = workflow
    runtime.kube.extra_pods = [pod(False, "worker-abc", "other-uid")]
    result = await graph.ainvoke({"question": "Why is this pod unhealthy?", "target": {}}, config)
    assert result["__interrupt__"][0].value["type"] == "clarification_required"
    assert len(result["candidates"]) == 2


def test_one_clear_target_does_not_need_clarification():
    candidates = target_candidates({"pods": [pod()]}, "Why is this pod unhealthy?")
    assert len(candidates) == 1 and candidates[0]["uid"] == "pod-uid"


async def test_pending_write_is_not_replayed(workflow):
    graph, runtime, config = workflow
    result = await start(graph, config)
    proposal = Proposal.model_validate(result["proposal"])
    proposal.state = "applying"
    await runtime.repo.put("proposals", proposal.id, proposal.model_dump(mode="json"))
    await graph.ainvoke(Command(resume={"proposal_id": proposal.id, "approved": True}), config)
    assert runtime.kube.writes == 0


async def test_new_runtime_resumes_durable_approval(workflow):
    graph, runtime, config = workflow
    result = await start(graph, config)
    saved = await runtime.repo.get("investigations", runtime.investigation_id)
    from kube_agent.models import Observation

    replacement = ScriptedRuntime(
        runtime.settings,
        runtime.repo,
        runtime.kube,
        runtime.knowledge,
        runtime.trace,
        runtime.emit,
        runtime.investigation_id,
        runtime.session,
        Budget(runtime.settings, saved["budget"]),
        observations=[Observation.model_validate(o) for o in saved["observations"]],
        facts=saved["facts"],
        target=saved["target"],
    )
    restarted = build_workflow(replacement, graph.checkpointer)
    completed = await restarted.ainvoke(
        Command(resume={"proposal_id": result["proposal"]["id"], "approved": False}), config
    )
    assert completed["outcome"]["status"] == "rejected"
    assert runtime.kube.writes == 0


async def test_service_target_cannot_be_routed_to_workload_only(workflow, monkeypatch):
    graph, runtime, config = workflow

    async def wrong_plan(schema, instruction, payload):
        if schema is Plan:
            return Plan(specialists=["workload"], hypotheses=[], steps=["Inspect workload"])
        return Review(
            diagnosis=Diagnosis(
                status="inconclusive",
                category="unknown",
                root_cause="Test review.",
                findings=[],
                recommended_action="Review the collected network evidence.",
            )
        )

    monkeypatch.setattr(runtime, "structured", wrong_plan)
    result = await graph.ainvoke(
        {
            "question": "Please investigate the checkout workload.",
            "target": {"kind": "service", "name": "checkout"},
        },
        config,
    )
    assert result["plan"]["specialists"] == ["network"]
    assert "network_report" in result and "workload_report" not in result
    tools = {o.tool for o in runtime.observations}
    assert {"get_service", "get_endpoint_slices"} <= tools
    assert "get_deployment" not in tools
    assert runtime.kube.writes == 0


async def test_slow_indexing_does_not_block_result_or_recovery(workflow):
    import asyncio

    from kube_agent.jobs import BackgroundWorker, JobQueue
    from kube_agent.learning import IncidentIndexer

    graph, runtime, config = workflow
    pause = await start(graph, config)
    gate = asyncio.Event()
    runtime.knowledge.ingest_incident.side_effect = lambda record: None

    async def slow_index(record):
        await gate.wait()

    runtime.knowledge.ingest_incident.side_effect = slow_index
    result = await asyncio.wait_for(
        graph.ainvoke(
            Command(resume={"proposal_id": pause["proposal"]["id"], "approved": True}), config
        ),
        2,
    )
    assert result["outcome"]["status"] == "resolved"
    runtime.knowledge.ingest_incident.assert_not_awaited()
    job = await runtime.repo.get("jobs", result["learning_job_id"])
    assert job["status"] == "pending"
    worker = BackgroundWorker(
        JobQueue(runtime.repo),
        {"index_incident": IncidentIndexer(runtime.repo, runtime.knowledge, runtime.trace)},
        runtime.trace,
    )
    task = asyncio.create_task(worker.run_once())
    await asyncio.sleep(0.01)
    assert not task.done()
    assert (await runtime.repo.get("investigations", runtime.investigation_id))[
        "status"
    ] == "completed"
    gate.set()
    await asyncio.wait_for(task, 2)
    assert (await runtime.repo.get("jobs", job["id"]))["status"] == "done"


async def test_missing_explicit_target_does_not_fall_back_to_another_resource(workflow):
    graph, runtime, config = workflow
    result = await graph.ainvoke(
        {
            "question": "Why is checkout unhealthy?",
            "target": {"kind": "service", "name": "does-not-exist"},
        },
        config,
    )
    assert result["__interrupt__"][0].value["type"] == "clarification_required"
    assert result["candidates"] == []
