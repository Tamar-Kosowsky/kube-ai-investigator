"""Bounded model calls, permission-specific tools, and evidence validation."""

import asyncio
import json
from dataclasses import dataclass, field
from time import monotonic

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from kube_agent.context import Budget, ContextManager, LimitReached, model_observations, token_count
from kube_agent.guardrails import redact
from kube_agent.models import (
    Observation,
    SpecialistReport,
    ToolError,
    ToolResult,
    new_id,
)
from kube_agent.prompts import (
    BASE,
    MODULES,
    SUMMARY,
    TOOL_DESCRIPTIONS,
    selected_modules,
    specialist_prompt,
)


@dataclass
class Runtime:
    settings: object
    repo: object
    kube: object
    knowledge: object
    trace: object
    emit: object
    investigation_id: str
    session: dict
    budget: Budget
    jobs: object | None = None
    observations: list[Observation] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    callbacks: list = field(default_factory=list)
    tool_cache: dict = field(default_factory=dict)
    knowledge_ids: set = field(default_factory=set)
    tool_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self):
        self.context = ContextManager(self.settings, self.trace, self.emit, self.summarize)
        self.knowledge_ids.update(
            hit["chunk"]["id"]
            for observation in self.observations
            if observation.tool == "search_knowledge"
            for hit in observation.data.get("passages", [])
        )

    @property
    def scope(self):
        return {
            "cluster_id": self.settings.cluster_id,
            "namespace": self.settings.namespace,
            "resource_uid": self.target.get("uid", ""),
            "resource_kind": self.target.get("kind", ""),
            "resource_name": self.target.get("name", ""),
        }

    async def persist(self):
        await self.repo.merge(
            "investigations",
            self.investigation_id,
            {
                "id": self.investigation_id,
                "session_id": self.session["id"],
                "observations": [o.model_dump(mode="json") for o in self.observations],
                "facts": self.facts,
                "budget": self.budget.snapshot(),
                "target": self.target,
                "trace_metadata": self.trace.metadata,
            },
        )

    def model(self):
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for live model investigations")
        return ChatOpenAI(
            model=self.settings.model_name,
            reasoning_effort=self.settings.model_reasoning_effort,
            api_key=self.settings.openai_api_key.get_secret_value(),
            max_tokens=1500,
            timeout=35,
            max_retries=0,
        )

    async def structured(self, schema, instruction, payload):
        messages = [
            SystemMessage(content=BASE + "\n" + instruction),
            HumanMessage(content=json.dumps(redact(payload), default=str)),
        ]
        tools = schema.model_json_schema()
        messages = await self.context.prepare(messages, tools)
        request_tokens = token_count([m.model_dump() for m in messages]) + token_count(tools)
        start = monotonic()
        for attempt in range(2):
            await self.budget.take_model(request_tokens)
            await self.persist()
            try:
                result = (
                    await self.model()
                    .with_structured_output(schema)
                    .ainvoke(
                        messages,
                        config={
                            "callbacks": self.callbacks,
                            "metadata": {"investigation_id": self.investigation_id},
                        },
                    )
                )
                await self.trace.record(
                    "model_completed",
                    schema=schema.__name__,
                    latency=monotonic() - start,
                    result=result.model_dump(mode="json"),
                )
                return result
            except Exception as exc:
                await self.trace.record("model_error", error=type(exc).__name__)
                if attempt or getattr(exc, "status_code", None) not in {429, 500, 502, 503, 504}:
                    raise

        raise RuntimeError("Model unavailable")

    async def summarize(self, messages):
        from pydantic import BaseModel, Field

        class Summary(BaseModel):
            text: str = Field(max_length=2200)

        # Bypass ContextManager here to prevent recursive compaction.
        content = json.dumps([m.model_dump() for m in messages], default=str)[-14000:]
        await self.budget.take_model(
            token_count(content) + 200,
            reserve_models=2,
            reserve_tokens=min(self.settings.context_limit, self.settings.max_input_tokens // 3),
        )
        result = (
            await self.model()
            .with_structured_output(Summary)
            .ainvoke(
                [
                    SystemMessage(content=SUMMARY),
                    HumanMessage(content=redact(content)),
                ],
                config={"callbacks": self.callbacks},
            )
        )
        return result.text

    async def read(self, name, arguments, fresh=False, verification=False):
        key = json.dumps([name, arguments], sort_keys=True)
        if not fresh and key in self.tool_cache:
            return self.tool_cache[key]
        if not verification:
            await self.budget.take("tools")
        call_id = new_id()
        await self.emit(
            "tool_started", {"tool": name, "tool_call_id": call_id, "arguments": arguments}
        )
        start = monotonic()
        error = None
        data = {}
        try:
            if name == "search_knowledge":
                hits = await self.knowledge.search(arguments["query"], self.scope, self.facts)
                self.knowledge_ids.update(h.chunk.id for h in hits)
                data = {"passages": [h.model_dump(mode="json") for h in hits]}
            else:
                for attempt in range(2):
                    try:
                        data = await self.kube.read(name, arguments)
                        break
                    except Exception as exc:
                        if attempt or getattr(exc, "status", None) not in {429, 500, 502, 503, 504}:
                            raise
                        if not verification:
                            await self.budget.take("tools")
            data = redact(data)
        except LimitReached:
            raise
        except Exception as exc:
            error = ToolError(
                code=str(getattr(exc, "status", type(exc).__name__)),
                message="Read failed. Check scope, resource identity, or connectivity.",
                retryable=getattr(exc, "status", None) in {429, 500, 503},
            )
        observation = Observation(tool_call_id=call_id, tool=name, data=data, success=error is None)
        async with self.tool_lock:
            self.observations.append(observation)
            configs = self.facts.setdefault("resource_configs", {})
            if name == "list_workloads" and not error:
                configs = {}
                self.facts["resource_configs"] = configs
                for kind, items in (
                    ("deployment", data.get("deployments", [])),
                    ("service", data.get("services", [])),
                ):
                    for item in items:
                        if item.get("config_hash"):
                            configs[f"{kind}/{item['metadata']['name']}"] = item["config_hash"]
            if name in {"get_deployment", "get_service"} and not error:
                kind = "deployment" if name == "get_deployment" else "service"
                configs[f"{kind}/{data['metadata']['name']}"] = data["config_hash"]
            if configs:
                from kube_agent.knowledge import digest

                self.facts["config_hash"] = digest(configs)
            if name == "get_deployment" and not error:
                self.facts.update(
                    {
                        "deployment": data,
                        "deployment_config_hash": data["config_hash"],
                        "resource_uid": self.target.get("uid", ""),
                        "has_readiness_probe": any(
                            c.get("readinessProbe") for c in data["configuration"]["containers"]
                        ),
                    }
                )
            if name == "list_pods" and not error:
                self.facts["has_container_failure"] = any(
                    c.get("state", {}).get("waiting")
                    for p in data.get("pods", [])
                    for c in p.get("status", {}).get("containerStatuses", [])
                )
            await self.persist()
        result = ToolResult(
            tool_call_id=call_id,
            success=error is None,
            data=data,
            error=error,
            observation_ids=[observation.id],
            truncated=bool(data.get("truncated")),
        )
        self.tool_cache[key] = result
        await self.trace.record(
            "tool_completed",
            tool=name,
            arguments=arguments,
            result=result.model_dump(mode="json"),
            latency=monotonic() - start,
        )
        await self.emit(
            "tool_completed",
            {
                "tool": name,
                "tool_call_id": call_id,
                "success": result.success,
                "observation_ids": result.observation_ids,
            },
        )
        return result


class SpecialistLimitReached(LimitReached):
    """Stop this specialist while preserving evidence for the manager."""


def described_tool(function):
    function.__doc__ = TOOL_DESCRIPTIONS[function.__name__]
    return tool(function)


def specialist_tools(runtime: Runtime, role: str):
    count = 0

    async def invoke(name, args):
        nonlocal count
        count += 1
        if count > 6:
            raise SpecialistLimitReached("Specialist tool limit reached")
        return (await runtime.read(name, args)).model_dump(mode="json")

    @described_tool
    async def list_pods(label_selector: str = "") -> dict:
        return await invoke("list_pods", {"label_selector": label_selector})

    @described_tool
    async def search_knowledge(query: str) -> dict:
        return await invoke("search_knowledge", {"query": query})

    @described_tool
    async def get_deployment(name: str) -> dict:
        return await invoke("get_deployment", {"name": name})

    @described_tool
    async def get_pod_events(pod_name: str) -> dict:
        return await invoke("get_pod_events", {"pod_name": pod_name})

    @described_tool
    async def get_pod_logs(pod_name: str, container: str, previous: bool = False) -> dict:
        return await invoke(
            "get_pod_logs", {"pod_name": pod_name, "container": container, "previous": previous}
        )

    @described_tool
    async def get_service(name: str) -> dict:
        return await invoke("get_service", {"name": name})

    @described_tool
    async def get_endpoint_slices(service_name: str) -> dict:
        return await invoke("get_endpoint_slices", {"service_name": service_name})

    shared = [list_pods, search_knowledge]
    return shared + (
        [get_deployment, get_pod_events, get_pod_logs]
        if role == "workload"
        else [get_service, get_endpoint_slices]
    )


class BoundedModel(AgentMiddleware):
    def __init__(self, runtime):
        self.runtime = runtime

    async def awrap_model_call(self, request, handler):
        schemas = [
            t.args_schema.model_json_schema() if hasattr(t, "args_schema") else str(t)
            for t in request.tools
        ]
        messages = ([request.system_message] if request.system_message else []) + list(
            request.messages
        )
        messages = await self.runtime.context.prepare(messages, schemas)
        system = next((m for m in messages if isinstance(m, SystemMessage)), None)
        messages = [m for m in messages if not isinstance(m, SystemMessage)]
        request_tokens = (
            token_count([m.model_dump() for m in messages])
            + token_count(schemas)
            + token_count(str(system))
        )
        try:
            await self.runtime.budget.take_model(
                request_tokens,
                reserve_models=2,
                reserve_tokens=min(
                    self.runtime.settings.context_limit, self.runtime.settings.max_input_tokens // 3
                ),
            )
        except LimitReached as exc:
            raise SpecialistLimitReached(
                "Specialist stopped to reserve final review capacity"
            ) from exc
        await self.runtime.persist()
        start = monotonic()
        result = await handler(request.override(messages=messages, system_message=system))
        await self.runtime.trace.record(
            "model_completed",
            role="specialist",
            latency=monotonic() - start,
            usage=[getattr(m, "usage_metadata", None) for m in result.result],
        )
        return result


async def investigate(runtime: Runtime, role: str, question: str, extra=""):
    modules = selected_modules(role, runtime.facts)
    await runtime.emit("specialist_started", {"specialist": role, "modules": modules})
    prompt = specialist_prompt(role)
    dynamic = {
        "question": question,
        "target": runtime.target,
        "scope": runtime.scope,
        "modules": {key: MODULES[key] for key in modules},
        "follow_up": extra,
        "facts": {
            key: runtime.facts[key]
            for key in ("has_readiness_probe", "has_container_failure", "incident_hint")
            if key in runtime.facts
        },
        "initial_observations": model_observations(
            [
                o
                for o in runtime.observations
                if o.tool == ("get_deployment" if role == "workload" else "get_service")
            ][-1:]
        ),
    }
    agent = create_agent(
        runtime.model(),
        tools=specialist_tools(runtime, role),
        system_prompt=prompt,
        response_format=SpecialistReport,
        middleware=[BoundedModel(runtime)],
        name=f"{role}_investigator",
    )
    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=json.dumps(redact(dynamic), default=str))]},
            config={"callbacks": runtime.callbacks, "recursion_limit": 18},
        )
    except SpecialistLimitReached:
        async with runtime.tool_lock:
            await runtime.persist()
        # The manager receives the full observation ledger and can still assess collected evidence.
        await runtime.trace.record("specialist_stopped", role=role, reason="tool_limit")
        await runtime.emit("specialist_stopped", {"specialist": role, "reason": "tool_limit"})
        return SpecialistReport(
            findings=[],
            uncertainties=[
                "Specialist tool limit reached. Review the recorded observations; do not assume unperformed checks passed."
            ],
        ).model_dump(mode="json")
    return result["structured_response"].model_dump(mode="json")
