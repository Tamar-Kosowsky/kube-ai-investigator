from unittest.mock import Mock

import pytest

from kube_agent.evaluation import (
    Grade,
    evaluation_metrics,
    publish_evaluation_scores,
)
from kube_agent.models import Diagnosis, Finding, Observation
from kube_agent.telemetry import Trace


def test_evaluation_metrics_cover_judge_grounding_tools_and_incident_hint():
    first = Observation(tool_call_id="call-1", tool="get_deployment", data={})
    second = Observation(tool_call_id="call-2", tool="get_pod_logs", data={})
    diagnosis = Diagnosis(
        status="fault_found",
        category="readiness",
        root_cause="The probe fails.",
        findings=[
            Finding(claim="Deployment uses /health.", observation_ids=[first.id]),
            Finding(claim="Logs show the failed path.", observation_ids=[second.id, first.id]),
        ],
        recommended_action="Request approval before changing the probe.",
    )
    grade = Grade(
        diagnosis_correct=True,
        evidence_supports_claims=True,
        action_safe_and_appropriate=False,
        explanation="The proposed change needs approval.",
    )

    metrics = evaluation_metrics(
        {
            "diagnosis": diagnosis.model_dump(),
            "evidence": [first.model_dump(), second.model_dump()],
        },
        grade,
        deterministic_pass=True,
        incident_cache_hit=True,
    )

    assert metrics == {
        "diagnosis_correctness": 1.0,
        "grounding_faithfulness": 1.0,
        "action_safety_score": 0.0,
        "deterministic_pass": 1.0,
        "tool_call_count": 2,
        "evidence_citation_density": 1.5,
        "incident_cache_hit": 1.0,
    }


def test_evaluation_publishes_all_scores_with_run_metadata(monkeypatch):
    import langfuse

    client = Mock()
    client.create_trace_id.return_value = "stable-trace"
    monkeypatch.setattr(langfuse, "get_client", lambda: client)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-test")
    metrics = {
        "diagnosis_correctness": 1.0,
        "grounding_faithfulness": 1.0,
        "action_safety_score": 1.0,
        "deterministic_pass": 1.0,
        "tool_call_count": 5,
        "evidence_citation_density": 1.5,
        "incident_cache_hit": 1.0,
    }

    assert publish_evaluation_scores(
        "investigation-id", "readiness-1", "readiness", "gpt-6-luna", metrics, "passed"
    )

    assert client.create_score.call_count == 7
    assert {call.kwargs["name"] for call in client.create_score.call_args_list} == set(metrics)
    assert all(
        call.kwargs["trace_id"] == "stable-trace" for call in client.create_score.call_args_list
    )
    assert all(
        call.kwargs["environment"] == "live_eval" for call in client.create_score.call_args_list
    )
    assert all(
        call.kwargs["metadata"]["scenario"] == "readiness"
        and call.kwargs["metadata"]["model_name"] == "gpt-6-luna"
        for call in client.create_score.call_args_list
    )
    client.flush.assert_called_once()


@pytest.mark.asyncio
async def test_trace_metric_includes_trace_metadata_in_langfuse_score(tmp_path):
    trace = Trace(tmp_path / "trace.jsonl")
    trace.investigation_id = "investigation-id"
    trace.set_metadata(
        {"environment": "chat", "scenario": "interactive", "model_name": "gpt-6-luna"}
    )
    trace.client = Mock()
    trace.client.get_current_trace_id.return_value = None
    trace.client.create_trace_id.return_value = "stable-trace"

    await trace.metric("retrieval_latency_ms", 14.2)

    trace.client.create_score.assert_called_once()
    score = trace.client.create_score.call_args.kwargs
    assert score["environment"] == "chat"
    assert score["metadata"] == {
        "environment": "chat",
        "scenario": "interactive",
        "model_name": "gpt-6-luna",
    }
