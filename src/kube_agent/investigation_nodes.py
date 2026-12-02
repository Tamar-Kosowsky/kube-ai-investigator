"""Target selection, planning, and specialist dispatch."""

from langgraph.types import interrupt

from kube_agent.guardrails import constrain_plan, unhealthy
from kube_agent.models import Plan, Target
from kube_agent.prompts import SUPERVISOR
from kube_agent.routing import classify_target


def target_candidates(overview: dict, question: str):
    q = question.lower()
    resources = [
        (kind, item)
        for kind, key in [("pod", "pods"), ("deployment", "deployments"), ("service", "services")]
        for item in overview.get(key, [])
    ]
    explicit_kind = next((kind for kind in ("service", "deployment", "pod") if kind in q), None)
    named = [
        (k, r)
        for k, r in resources
        if r["metadata"]["name"].lower() in q and (not explicit_kind or explicit_kind == k)
    ]
    if not explicit_kind and len(named) > 1:
        named = [(k, r) for k, r in named if k == "deployment"] or named
    choices = named or [
        (k, r)
        for k, r in resources
        if k == (explicit_kind or "pod") and (k != "pod" or unhealthy(r))
    ]
    return [
        Target(kind=k, name=r["metadata"]["name"], uid=r["metadata"]["uid"]).model_dump()
        for k, r in choices
    ]


class InvestigationNodes:
    def __init__(self, runtime, investigator):
        self.runtime = runtime
        self.investigator = investigator

    async def resolve_target(self, state):
        runtime = self.runtime
        overview = await runtime.read("list_workloads", {}, fresh=True)
        if not overview.success or overview.data.get("truncated"):
            raise ValueError("Resource discovery failed or was truncated. Narrow the namespace.")
        candidates = target_candidates(overview.data, state["question"])
        requested = state.get("target")
        if requested:
            all_resources = [
                (kind, item)
                for kind, key in [
                    ("pod", "pods"),
                    ("deployment", "deployments"),
                    ("service", "services"),
                ]
                for item in overview.data.get(key, [])
            ]
            match = [
                Target(
                    kind=kind, name=item["metadata"]["name"], uid=item["metadata"]["uid"]
                ).model_dump()
                for kind, item in all_resources
                if kind == requested["kind"] and item["metadata"]["name"] == requested["name"]
            ]
            if match and (not requested.get("uid") or match[0]["uid"] == requested["uid"]):
                candidates = match
            else:
                candidates = []
        if len(candidates) > 1:
            selected = await classify_target(runtime, state["question"], candidates)
            if selected:
                candidates = [selected]
        if len(candidates) == 1:
            runtime.target = candidates[0]
            runtime.session["selected_target"] = runtime.target
            await runtime.emit("target_selected", runtime.target)
            await runtime.persist()
            return {"target": runtime.target, "candidates": candidates}
        return {"target": {}, "candidates": candidates}

    async def clarification_gate(self, state):
        answer = interrupt(
            {
                "type": "clarification_required",
                "question": "Which resource should I investigate? Give its kind and exact name.",
                "candidates": state["candidates"],
            }
        )
        target = Target.model_validate(answer["target"])
        # Resume through fresh discovery; a user-supplied resource must still exist.
        return {"target": target.model_dump()}

    async def lookup_incident_hint(self, state):
        runtime = self.runtime
        runtime.target = state["target"]
        target = Target.model_validate(runtime.target)
        if target.kind == "deployment":
            await runtime.read("get_deployment", {"name": target.name}, fresh=True)
        try:
            hint = await runtime.knowledge.semantic_hint(
                state["question"], runtime.scope, runtime.facts, runtime.settings.cache_similarity
            )
            if hint:
                runtime.facts["incident_hint"] = hint
                await runtime.emit("incident_hint", hint)
        except Exception:
            await runtime.trace.record("cache_unavailable")
        return {}

    async def supervisor_plan(self, state):
        runtime = self.runtime
        if state.get("follow_up"):
            return {
                "plan": Plan(
                    specialists=[state["follow_up"]],
                    hypotheses=[],
                    steps=[state["follow_up_question"]],
                ).model_dump()
            }
        plan = await runtime.structured(
            Plan,
            SUPERVISOR,
            {
                "question": state["question"],
                "target": runtime.target,
                "facts": runtime.facts,
                "history": runtime.session.get("history", [])[-6:],
                "summary": runtime.session.get("summary", ""),
            },
        )
        # The selected resource fixes the minimum tool scope, regardless of free text.
        suggested = plan.specialists
        plan, corrected = constrain_plan(plan, runtime.target)
        if corrected:
            await runtime.trace.record(
                "plan_scope_corrected", suggested=suggested, required=plan.specialists[0]
            )
        await runtime.emit("plan_created", plan.model_dump())
        return {"plan": plan.model_dump()}

    async def workload_investigator(self, state):
        runtime = self.runtime
        report = await self.investigator(
            runtime, "workload", state["question"], state.get("follow_up_question", "")
        )
        return {"workload_report": report}

    async def network_investigator(self, state):
        runtime = self.runtime
        report = await self.investigator(
            runtime, "network", state["question"], state.get("follow_up_question", "")
        )
        return {"network_report": report}
