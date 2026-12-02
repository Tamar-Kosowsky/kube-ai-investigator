"""Pure rules for the fixed executor, explicit approval, and recovery checks."""

from kube_agent.guardrails import unhealthy
from kube_agent.models import now


def approval_status(proposal, decision):
    if decision.get("proposal_id") != proposal.id:
        raise ValueError("Approval does not match the persisted proposal")
    if proposal.expires_at <= now():
        return "expired"
    if not decision.get("approved"):
        return "rejected"
    return None


def validate_write_access(proposal, writer):
    if not writer or proposal.deployment != "checkout" or proposal.expires_at <= now():
        raise PermissionError("Writer unavailable, unsupported target, or expired proposal")


def validate_write_target(proposal, current):
    meta = current["metadata"]
    if meta["uid"] != proposal.uid or meta["resourceVersion"] != proposal.resource_version:
        raise ValueError("Resource changed; new investigation and approval required")
    containers = current["spec"]["template"]["spec"]["containers"]
    if len(containers) != 1 or containers[0]["name"] != "app":
        raise ValueError("Unsupported pod template")


def readiness_fix_eligible(diagnosis, facts, observations):
    deployment = facts.get("deployment", {})
    containers = deployment.get("configuration", {}).get("containers", [])
    logs = [o for o in observations if o.tool == "get_pod_logs" and o.success]
    current_logs_confirm_contract = any(
        "readiness endpoint: /ready" in o.data.get("logs", "") for o in logs
    )
    deployment_uid = deployment.get("metadata", {}).get("uid")
    verified_incident_confirms_contract = any(
        hit.get("chunk", {}).get("source_type") == "incident"
        and hit.get("chunk", {}).get("document_id", "").startswith("incident-")
        and hit.get("score", 0) >= 0.90
        and hit.get("chunk", {}).get("metadata", {}).get("review") == "agent_verified"
        and hit.get("chunk", {}).get("metadata", {}).get("lifecycle") == "active"
        and hit.get("chunk", {}).get("metadata", {}).get("scope", {}).get("resource_uid")
        == deployment_uid
        and "/health" in hit.get("chunk", {}).get("text", "")
        and "/ready" in hit.get("chunk", {}).get("text", "")
        for observation in observations
        if observation.tool == "search_knowledge" and observation.success
        for hit in observation.data.get("passages", [])
    )
    logs_confirm_probe_failure = any(
        "/health" in o.data.get("logs", "") and "404" in o.data.get("logs", "") for o in logs
    )
    live_endpoint_confirmed = current_logs_confirm_contract
    eligible = (
        diagnosis.status == "fault_found"
        and diagnosis.category == "readiness"
        and (deployment.get("metadata", {}).get("name") == "checkout")
        and (len(containers) == 1)
        and (containers[0]["name"] == "app")
        and (containers[0].get("readinessProbe", {}).get("httpGet", {}).get("path") == "/health")
        and (live_endpoint_confirmed or logs_confirm_probe_failure)
        and (current_logs_confirm_contract or verified_incident_confirms_contract)
    )
    return eligible


def recovery_is_healthy(deployment, pods, proposal_uid):
    status = deployment.data.get("status", {})
    generation = deployment.data.get("metadata", {}).get("generation", 0)
    healthy = (
        deployment.success
        and pods.success
        and (deployment.data.get("metadata", {}).get("uid") == proposal_uid)
        and (
            deployment.data.get("configuration", {})
            .get("containers", [{}])[0]
            .get("readinessProbe", {})
            .get("httpGet", {})
            .get("path")
            == "/ready"
        )
        and pods.data.get("pods")
        and all(not unhealthy(p) for p in pods.data["pods"])
        and (status.get("observedGeneration", 0) >= generation)
        and (status.get("updatedReplicas", 0) >= deployment.data.get("desired_replicas", 1))
        and (status.get("readyReplicas", 0) >= deployment.data.get("desired_replicas", 1))
    )
    return bool(healthy)
