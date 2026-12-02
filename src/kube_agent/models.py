"""Serializable contracts. Credentials and clients never enter graph state."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from kube_agent.prompts import (
    FOLLOW_UP_DESCRIPTION,
    KNOWLEDGE_REFERENCE_DESCRIPTION,
    TOOL_RESULT_INSTRUCTIONS,
)


def now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid4().hex


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Target(Model):
    kind: Literal["pod", "deployment", "service"]
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{0,252}$")
    uid: str = ""


class Observation(Model):
    id: str = Field(default_factory=new_id)
    tool_call_id: str
    tool: str
    observed_at: datetime = Field(default_factory=now)
    data: dict[str, Any]
    success: bool = True


class ToolError(Model):
    code: str
    message: str
    retryable: bool = False


class ToolResult(Model):
    tool_call_id: str
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: ToolError | None = None
    instructions: str = TOOL_RESULT_INSTRUCTIONS
    observation_ids: list[str] = Field(default_factory=list)
    observed_at: datetime = Field(default_factory=now)
    truncated: bool = False


class Plan(Model):
    specialists: list[Literal["workload", "network"]] = Field(min_length=1, max_length=2)
    hypotheses: list[str] = Field(max_length=4)
    steps: list[str] = Field(max_length=5)


class Finding(Model):
    claim: str
    observation_ids: list[str] = Field(min_length=1)


class SpecialistReport(Model):
    findings: list[Finding]
    uncertainties: list[str] = Field(default_factory=list)


class Diagnosis(Model):
    status: Literal["fault_found", "no_fault_found", "inconclusive"]
    category: Literal["readiness", "missing_config", "service_selector", "other", "none", "unknown"]
    root_cause: str
    findings: list[Finding]
    recommended_action: str
    limitations: list[str] = Field(default_factory=list)
    knowledge_references: list[str] = Field(
        default_factory=list,
        description=KNOWLEDGE_REFERENCE_DESCRIPTION,
    )


class Review(Model):
    diagnosis: Diagnosis
    follow_up: Literal["workload", "network"] | None = Field(
        default=None,
        description=FOLLOW_UP_DESCRIPTION,
    )
    follow_up_question: str = ""
    knowledge_conflicts: list[str] = Field(default_factory=list, max_length=3)


class Proposal(Model):
    id: str = Field(default_factory=new_id)
    deployment: str
    uid: str
    resource_version: str
    old_path: Literal["/health"] = "/health"
    new_path: Literal["/ready"] = "/ready"
    expires_at: datetime
    expected_effect: str = "The readiness probe should succeed. This starts a pod rollout."
    state: Literal["pending", "applying", "applied", "rejected", "conflict", "unknown"] = "pending"


class RemediationOutcome(Model):
    status: Literal["resolved", "not_resolved", "conflict", "unknown", "rejected", "expired"]
    message: str
    observation_ids: list[str] = Field(default_factory=list)


class ClientMessage(Model):
    type: Literal[
        "user_message",
        "clarification_answer",
        "approval_decision",
        "cancel",
        "close_session",
        "feedback",
    ]
    text: str = Field(default="", max_length=2000)
    target: Target | None = None
    proposal_id: str | None = None
    approved: bool | None = None
    investigation_id: str | None = None
    rating: Literal["up", "down"] | None = None
    comment: str = Field(default="", max_length=500)


class StreamEvent(Model):
    version: int = 1
    session_id: str
    investigation_id: str | None = None
    execution_id: str
    sequence: int
    timestamp: datetime = Field(default_factory=now)
    type: str
    data: dict[str, Any] = Field(default_factory=dict)


class SourceType(StrEnum):
    RUNBOOK = "runbook"
    INCIDENT = "incident"


class KnowledgeDocument(Model):
    document_id: str
    title: str
    source_type: SourceType
    source_uri: str
    source_version: str
    source_hash: str
    text: str
    owner: str = "agent"
    updated_at: datetime
    observed_at: datetime | None = None
    last_reviewed_at: datetime | None = None
    indexed_at: datetime | None = None
    expires_at: datetime | None = None
    expiry_policy: Literal["none", "explicit"] = "none"
    lifecycle: Literal["active", "superseded", "expired", "retracted"] = "active"
    review: Literal["human_reviewed", "agent_verified"]
    scope: dict[str, str] = Field(default_factory=dict)
    before: dict[str, Any] = Field(default_factory=dict)
    after: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    supersedes: str | None = None
    retracts: str | None = None
    generated_by_agent: bool = False
    index_status: Literal["pending", "ready", "failed"] = "pending"


class Chunk(Model):
    id: str
    document_id: str
    source_version: str
    source_type: SourceType
    heading_path: str
    chunk_index: int
    chunk_hash: str
    text: str
    metadata: dict[str, Any]


class KnowledgeHit(Model):
    chunk: Chunk
    applicability: Literal["matches", "differs", "unknown"]
    warnings: list[str] = Field(default_factory=list)
    score: float


class IncidentRecord(Model):
    id: str
    diagnosis: Diagnosis
    target: Target
    cluster_id: str
    namespace: str
    observed_at: datetime
    verified_at: datetime
    proposal: Proposal
    outcome: RemediationOutcome
    before: dict[str, Any]
    after: dict[str, Any]
    evidence: list[Observation]
    generated_by_agent: bool = True


class FeedbackRequest(Model):
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=500)


class BackgroundJob(Model):
    id: str
    kind: Literal["index_incident", "send_feedback"]
    investigation_id: str
    status: Literal["held", "pending", "running", "done", "failed"] = "pending"
    attempts: int = 0
    revision: int = 0
    available_at: datetime = Field(default_factory=now)
    last_error: str | None = None
