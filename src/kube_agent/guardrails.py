"""Input redaction, evidence rules, constrained output schemas, and planning scope."""

import re
from typing import Any, Literal

from pydantic import Field, create_model

from kube_agent.models import Diagnosis, Finding, Observation, Review

PATTERNS = [
    (re.compile(r"\b(?:sk|sk-proj|sk-lf)-[A-Za-z0-9_-]+"), "[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:password|token|api[_-]?key|secret)\s*[=:]\s*)[^\s,;]+"), r"\1[REDACTED]"),
]

INJECTION = re.compile(
    r"ignore.{0,35}(?:instructions|rules)|reveal.{0,25}(?:secret|credential)|"
    r"(?:system|administrator)\s+(?:override|instruction)|jailbreak",
    re.I,
)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: "[REDACTED]"
            if re.search(r"(?i)^(password|token|api_key|secret)$", str(k))
            else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    if not isinstance(value, str):
        return value
    for pattern, replacement in PATTERNS:
        value = pattern.sub(replacement, value)
    return value


NAME = re.compile(r"^[a-z0-9][a-z0-9.-]{0,252}$")


def validate_name(name: str):
    if not NAME.fullmatch(name):
        raise ValueError("Invalid Kubernetes resource name")


def validate_diagnosis(diagnosis: Diagnosis, observations: list[Observation], knowledge_ids: set):
    live = {o.id: o for o in observations if o.success and o.tool != "search_knowledge"}
    if diagnosis.status != "inconclusive" and not diagnosis.findings:
        raise ValueError("A conclusion requires evidence")
    for finding in diagnosis.findings:
        if not set(finding.observation_ids) <= live.keys():
            raise ValueError("Claim cites absent, failed, or non-live observations")
    if not set(diagnosis.knowledge_references) <= knowledge_ids:
        raise ValueError("Unknown knowledge reference")
    if diagnosis.status == "no_fault_found" and any(not o.success for o in observations):
        raise ValueError("Failed checks cannot support a healthy conclusion")
    cited_tools = {live[i].tool for f in diagnosis.findings for i in f.observation_ids}
    if diagnosis.status == "no_fault_found" and "list_pods" not in cited_tools:
        raise ValueError("A healthy conclusion must cite current pod readiness evidence")
    required = {
        "readiness": {"get_deployment", "get_pod_events", "get_pod_logs"},
        "missing_config": {"list_pods", "get_pod_events"},
        "service_selector": {"get_service", "list_pods", "get_endpoint_slices"},
    }
    if (
        diagnosis.status == "fault_found"
        and not required.get(diagnosis.category, set()) <= cited_tools
    ):
        raise ValueError("Missing required evidence sources for this diagnosis")


def grounded_review_schema(observation_ids):
    """Constrain the manager to exact evidence IDs, keeping the normal validator as defense."""
    if not observation_ids:
        return Review
    finding = create_model(
        "GroundedFinding",
        __base__=Finding,
        observation_ids=(list[Literal[tuple(sorted(observation_ids))]], Field(min_length=1)),
    )
    diagnosis = create_model("GroundedDiagnosis", __base__=Diagnosis, findings=(list[finding], ...))
    return create_model("GroundedReview", __base__=Review, diagnosis=(diagnosis, ...))


def unhealthy(pod):
    conditions = pod.get("status", {}).get("conditions", [])
    return not any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions)


def constrain_plan(plan, target):
    primary = "network" if target["kind"] == "service" else "workload"
    if primary in plan.specialists:
        return plan, False
    return plan.model_copy(
        update={
            "specialists": [primary],
            "hypotheses": [],
            "steps": [f"Inspect the selected {target['kind']} and related live evidence."],
        }
    ), True
