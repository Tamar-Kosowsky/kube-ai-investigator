from types import SimpleNamespace

from kube_agent.models import Diagnosis
from kube_agent.remediation_guards import readiness_fix_eligible


def inputs(logs, hint=None):
    diagnosis = Diagnosis(
        status="fault_found",
        category="readiness",
        root_cause="The /health probe receives 404.",
        recommended_action="Propose the verified endpoint.",
        findings=[],
    )
    facts = {
        "deployment": {
            "metadata": {"name": "checkout", "uid": "uid-1"},
            "configuration": {
                "containers": [
                    {
                        "name": "app",
                        "readinessProbe": {"httpGet": {"path": "/health"}},
                    }
                ]
            },
        }
    }
    observations = [SimpleNamespace(tool="get_pod_logs", success=True, data={"logs": logs})]
    if hint:
        observations.append(
            SimpleNamespace(
                tool="search_knowledge",
                success=True,
                data={
                    "passages": [
                        {
                            "score": 0.999,
                            "chunk": {
                                "source_type": "incident",
                                "document_id": "incident-verified-123",
                                "text": "Changed /health to /ready after verified recovery.",
                                "metadata": {
                                    "review": "agent_verified",
                                    "lifecycle": "active",
                                    "scope": {"resource_uid": "uid-1"},
                                },
                            },
                        }
                    ]
                },
            )
        )
    return diagnosis, facts, observations


def test_readiness_fix_accepts_fresh_application_contract_and_probe_failure():
    args = inputs("readiness endpoint: /ready; GET /health 404")
    assert readiness_fix_eligible(*args)


def test_readiness_fix_accepts_matching_verified_incident_plus_live_404():
    args = inputs("GET /health returned 404", hint=True)
    assert readiness_fix_eligible(*args)


def test_readiness_fix_rejects_historical_hint_without_live_failure():
    args = inputs("Application started successfully", hint=True)
    assert not readiness_fix_eligible(*args)


def test_readiness_fix_rejects_runbook_or_weak_similarity_as_endpoint_proof():
    args = inputs("GET /health returned 404")
    assert not readiness_fix_eligible(*args)
