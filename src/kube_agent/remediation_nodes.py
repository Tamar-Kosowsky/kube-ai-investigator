"""Durable approval, the fixed executor, and fresh recovery checks."""

import asyncio
from datetime import timedelta
from time import monotonic

from langgraph.types import interrupt

from kube_agent.models import Diagnosis, Proposal, RemediationOutcome, now
from kube_agent.remediation_guards import (
    approval_status,
    readiness_fix_eligible,
    recovery_is_healthy,
)


class RemediationNodes:
    def __init__(self, runtime):
        self.runtime = runtime

    async def prepare_remediation(self, state):
        runtime = self.runtime
        diagnosis = Diagnosis.model_validate(state["diagnosis"])
        eligible = readiness_fix_eligible(diagnosis, runtime.facts, runtime.observations)
        if not eligible:
            await runtime.emit("diagnosis_ready", diagnosis.model_dump(mode="json"))
            return {"proposal": None}
        # Only the fixed executor contract is supported; never execute a model-generated patch.
        current = await runtime.read("get_deployment", {"name": "checkout"}, fresh=True)
        if not current.success:
            await runtime.emit("diagnosis_ready", diagnosis.model_dump(mode="json"))
            return {"proposal": None}
        meta = current.data["metadata"]
        proposal = Proposal(
            deployment="checkout",
            uid=meta["uid"],
            resource_version=meta["resourceVersion"],
            expires_at=now() + timedelta(minutes=10),
        )
        await runtime.repo.put("proposals", proposal.id, proposal.model_dump(mode="json"))
        diagnosis = diagnosis.model_copy(
            update={
                "recommended_action": f"Propose changing {proposal.deployment} readiness from {proposal.old_path} to {proposal.new_path}. Explicit user approval is required before applying this change. After approval and the change, verify fresh pod readiness and rollout evidence."
            }
        )
        await runtime.emit("diagnosis_ready", diagnosis.model_dump(mode="json"))
        return {
            "diagnosis": diagnosis.model_dump(mode="json"),
            "proposal": proposal.model_dump(mode="json"),
            "before": current.data
            | {
                "config_hash": runtime.facts.get("config_hash"),
                "deployment_config_hash": current.data["config_hash"],
            },
        }

    async def approval_gate(self, state):
        runtime = self.runtime
        decision = interrupt({"type": "approval_required", "proposal": state["proposal"]})
        proposal = Proposal.model_validate(state["proposal"])
        status = approval_status(proposal, decision)
        if status:
            proposal.state = "rejected"
            await runtime.repo.put("proposals", proposal.id, proposal.model_dump(mode="json"))
            outcome = RemediationOutcome(status=status, message="No change was made.")
            return {"proposal": proposal.model_dump(mode="json"), "outcome": outcome.model_dump()}
        return {}

    async def apply_readiness_fix(self, state):
        runtime = self.runtime
        proposal = Proposal.model_validate(
            await runtime.repo.get("proposals", state["proposal"]["id"])
        )
        # A crash can leave an uncertain write; never blindly replay it.
        if proposal.state != "pending":
            return {
                "proposal": proposal.model_dump(mode="json"),
                "outcome": RemediationOutcome(
                    status="unknown",
                    message="A previous write may have run. Fresh checks will inspect recovery.",
                ).model_dump(),
            }
        proposal.state = "applying"
        await runtime.repo.put("proposals", proposal.id, proposal.model_dump(mode="json"))
        await runtime.emit("remediation_started", {"proposal_id": proposal.id})
        try:
            await runtime.kube.apply_readiness_fix(proposal)
            proposal.state = "applied"
            outcome = None
        except ValueError:
            proposal.state = "conflict"
            outcome = RemediationOutcome(
                status="conflict", message="Resource changed; a new proposal is required."
            ).model_dump()
        except Exception:
            proposal.state = "unknown"
            outcome = RemediationOutcome(
                status="unknown", message="Write outcome is uncertain; inspect fresh state."
            ).model_dump()
        await runtime.repo.put("proposals", proposal.id, proposal.model_dump(mode="json"))
        return {"proposal": proposal.model_dump(mode="json"), "outcome": outcome}

    async def verify_recovery(self, state):
        runtime = self.runtime
        runtime.budget.freeze()
        if state.get("outcome") and state["outcome"]["status"] == "conflict":
            return {}
        deadline = monotonic() + runtime.settings.verification_timeout
        ids = []
        while monotonic() < deadline:
            deployment = await runtime.read(
                "get_deployment", {"name": "checkout"}, fresh=True, verification=True
            )
            pods = await runtime.read(
                "list_pods", {"label_selector": "app=checkout"}, fresh=True, verification=True
            )
            ids = deployment.observation_ids + pods.observation_ids
            healthy = recovery_is_healthy(deployment, pods, state["proposal"]["uid"])
            await runtime.emit(
                "verification_updated", {"healthy": bool(healthy), "observation_ids": ids}
            )
            if healthy:
                await runtime.trace.metric("remediation_success", 1)
                return {
                    "outcome": RemediationOutcome(
                        status="resolved",
                        message="Fresh deployment and pod checks show readiness after the change.",
                        observation_ids=ids,
                    ).model_dump()
                }
            await asyncio.sleep(3)
        await runtime.trace.metric("remediation_success", 0)
        return {
            "outcome": RemediationOutcome(
                status="not_resolved",
                message="Recovery was not verified within the time limit.",
                observation_ids=ids,
            ).model_dump()
        }
