from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from kube_agent.agent import Runtime
from kube_agent.context import Budget
from kube_agent.graph_export import export_workflow
from kube_agent.routing import classify_target
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace
from kube_agent.workflow import build_workflow


@pytest.mark.parametrize(
    "choice,confidence,expected",
    [
        ("candidate_0", 0.99, True),
        ("candidate_0", 0.2, False),
        ("clarify", 0.99, False),
        ("invented-resource", 0.99, False),
    ],
)
async def test_decisions_only_selects_known_high_confidence_candidates(
    settings, tmp_path, emit, monkeypatch, choice, confidence, expected
):
    settings.openai_api_key = SecretStr("synthetic-test-key")
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.decisions.create.return_value = SimpleNamespace(
        answers=[SimpleNamespace(type="choice", choice=choice, confidence=confidence)],
        model="gpt-6-luna",
    )
    monkeypatch.setattr("kube_agent.routing.AsyncOpenAI", lambda **kwargs: client)
    repo = await Repository.open(tmp_path / "app.sqlite")
    runtime = Runtime(
        settings,
        repo,
        None,
        None,
        Trace(tmp_path / "trace.jsonl"),
        emit,
        "inv",
        {"id": "s"},
        Budget(settings),
    )
    candidates = [
        {"kind": "pod", "name": "checkout-api", "uid": "a"},
        {"kind": "pod", "name": "worker", "uid": "b"},
    ]
    try:
        result = await classify_target(runtime, "Inspect checkout", candidates)
        assert (result == candidates[0]) if expected else result is None
        assert runtime.budget.used["models"] == 1
        assert client.decisions.create.call_args.kwargs["model"] == "gpt-6-luna"
    finally:
        await repo.close()


async def test_decisions_failure_asks_for_clarification(settings, tmp_path, emit, monkeypatch):
    settings.openai_api_key = SecretStr("synthetic-test-key")
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.decisions.create.side_effect = TimeoutError()
    monkeypatch.setattr("kube_agent.routing.AsyncOpenAI", lambda **kwargs: client)
    repo = await Repository.open(tmp_path / "app.sqlite")
    runtime = Runtime(
        settings,
        repo,
        None,
        None,
        Trace(tmp_path / "trace.jsonl"),
        emit,
        "inv",
        {"id": "s"},
        Budget(settings),
    )
    try:
        assert (
            await classify_target(
                runtime, "Which pod", [{"kind": "pod", "name": "a"}, {"kind": "pod", "name": "b"}]
            )
            is None
        )
    finally:
        await repo.close()


def test_export_uses_the_complete_compiled_graph_without_credentials(tmp_path):
    graph = build_workflow(None, None).get_graph()
    assert len(graph.edges) >= 20
    paths = export_workflow(tmp_path)
    text = paths["mermaid"].read_text()
    assert "approval_gate" in text and "enqueue_incident_summary" in text
    assert any(
        e.source == "enqueue_incident_summary" and e.target == "finalize" for e in graph.edges
    )
    assert "digraph workflow" in paths["dot"].read_text()
