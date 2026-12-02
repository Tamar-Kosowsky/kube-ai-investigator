import json
from unittest.mock import AsyncMock

from conftest import FakeKube
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from kube_agent.agent import Runtime, investigate
from kube_agent.context import Budget
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace


class ToolCallingModel(BaseChatModel):
    """Exercises the actual LangChain agent loop; no network or scripted graph."""

    calls: int = 0
    observed_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "test-tool-model"

    def bind_tools(self, tools, **kwargs):
        self.observed_tool_names = [
            t.name if hasattr(t, "name") else t.get("function", t).get("name") for t in tools
        ]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        observations = [
            json.loads(m.content)
            for m in messages
            if isinstance(m, ToolMessage) and m.name == "list_pods"
        ]
        if not observations:
            message = AIMessage(
                content="", tool_calls=[{"name": "list_pods", "args": {}, "id": "pods-call"}]
            )
        else:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "SpecialistReport",
                        "id": "final-call",
                        "args": {
                            "findings": [
                                {
                                    "claim": "Pod is not ready",
                                    "observation_ids": observations[-1]["observation_ids"],
                                }
                            ],
                            "uncertainties": ["Need more evidence for a root cause"],
                        },
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=message)])


async def test_real_create_agent_tools_and_budget(settings, tmp_path, emit, monkeypatch):
    repo = await Repository.open(tmp_path / "app.sqlite")
    runtime = Runtime(
        settings,
        repo,
        FakeKube(),
        AsyncMock(),
        Trace(tmp_path / "trace.jsonl"),
        emit,
        "run",
        {"id": "session"},
        Budget(settings),
    )
    model = ToolCallingModel()
    monkeypatch.setattr(runtime, "model", lambda: model)
    try:
        report = await investigate(runtime, "workload", "Why unhealthy?")
        assert report["findings"][0]["observation_ids"] == [runtime.observations[0].id]
        assert model.calls == runtime.budget.used["models"] == 2
        assert "fix_readiness_probe" not in model.observed_tool_names
        assert "get_service" not in model.observed_tool_names
    finally:
        await repo.close()


class RepeatingToolModel(ToolCallingModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": "list_pods", "args": {}, "id": f"pods-{index}"} for index in range(7)
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


async def test_specialist_limit_preserves_evidence_for_manager(
    settings, tmp_path, emit, monkeypatch
):
    repo = await Repository.open(tmp_path / "app.sqlite")
    runtime = Runtime(
        settings,
        repo,
        FakeKube(),
        AsyncMock(),
        Trace(tmp_path / "trace.jsonl"),
        emit,
        "bounded-run",
        {"id": "session"},
        Budget(settings),
    )
    model = RepeatingToolModel()
    monkeypatch.setattr(runtime, "model", lambda: model)
    try:
        report = await investigate(runtime, "workload", "Why unhealthy?")
        assert "tool limit reached" in report["uncertainties"][0]
        assert runtime.observations and runtime.observations[0].tool == "list_pods"
        assert runtime.budget.used["tools"] <= 6
        assert model.calls == 1
        assert any(call.args[0] == "specialist_stopped" for call in emit.await_args_list)
        saved = await repo.get("investigations", runtime.investigation_id)
        assert saved["observations"]
    finally:
        await repo.close()
