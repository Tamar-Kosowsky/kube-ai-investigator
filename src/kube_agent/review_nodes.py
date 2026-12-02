"""Manager review and deterministic evidence validation."""

from kube_agent.context import model_observations
from kube_agent.guardrails import grounded_review_schema, validate_diagnosis
from kube_agent.models import Diagnosis, now
from kube_agent.prompts import MANAGER


class ReviewNodes:
    def __init__(self, runtime):
        self.runtime = runtime

    async def manager_review(self, state):
        runtime = self.runtime
        schema = grounded_review_schema(
            {o.id for o in runtime.observations if o.success and o.tool != "search_knowledge"}
        )
        review = await runtime.structured(
            schema,
            MANAGER,
            {
                "question": state["question"],
                "target": runtime.target,
                "reports": {k: state.get(k) for k in ("workload_report", "network_report")},
                "observations": model_observations(runtime.observations),
                "allowed_knowledge_ids": sorted(runtime.knowledge_ids),
                "follow_up_available": not state.get("follow_up_used"),
                "validation_error": state.get("validation_error", ""),
            },
        )
        for index, description in enumerate(review.knowledge_conflicts):
            await runtime.repo.put(
                "knowledge_reviews",
                f"{runtime.investigation_id}-{index}",
                {
                    "description": description,
                    "observed_at": now().isoformat(),
                    "investigation_id": runtime.investigation_id,
                    "knowledge_references": sorted(runtime.knowledge_ids),
                    "observation_ids": [o.id for o in runtime.observations],
                    "status": "needs_human_review",
                },
            )
            await runtime.emit("knowledge_warning", {"message": description})
        if review.follow_up and (not state.get("follow_up_used")):
            return {
                "follow_up": review.follow_up,
                "follow_up_question": review.follow_up_question,
                "follow_up_used": True,
            }
        return {"diagnosis": review.diagnosis.model_dump(mode="json"), "follow_up": ""}

    async def validate(self, state):
        runtime = self.runtime
        diagnosis = Diagnosis.model_validate(state["diagnosis"])
        try:
            validate_diagnosis(diagnosis, runtime.observations, runtime.knowledge_ids)
            return {"validation_error": ""}
        except ValueError as exc:
            if state.get("repair_used"):
                result = Diagnosis(
                    status="inconclusive",
                    category="unknown",
                    root_cause="Evidence did not support a reliable diagnosis.",
                    findings=[],
                    recommended_action="Ask an operator to inspect the recorded evidence.",
                    limitations=[str(exc)],
                )
                return {"diagnosis": result.model_dump(), "validation_error": ""}
            return {"validation_error": str(exc), "repair_used": True}
