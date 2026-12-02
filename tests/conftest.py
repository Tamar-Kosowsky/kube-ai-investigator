from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from kube_agent.models import now
from kube_agent.settings import Settings


def deployment(path="/health", version="1"):
    return {
        "metadata": {
            "name": "checkout",
            "uid": "deploy-uid",
            "resourceVersion": version,
            "generation": int(version),
        },
        "configuration": {
            "containers": [
                {
                    "name": "app",
                    "image": "demo:v1",
                    "readinessProbe": {"httpGet": {"path": path, "port": 8080}},
                }
            ],
            "labels": {"app": "checkout"},
        },
        "status": {
            "observedGeneration": int(version),
            "readyReplicas": int(path == "/ready"),
            "updatedReplicas": 1,
        },
        "config_hash": f"config-{path}",
    }


def pod(ready=False, name="checkout-abc", uid="pod-uid"):
    return {
        "metadata": {"name": name, "uid": uid, "labels": {"app": "checkout"}},
        "status": {
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "containerStatuses": [{"name": "app", "ready": ready, "state": {"running": {}}}],
        },
    }


class FakeKube:
    def __init__(self):
        self.fixed = False
        self.writes = 0
        self.extra_pods = []
        self.fail = set()
        self.calls = []

    async def read(self, tool, args):
        self.calls.append((tool, args))
        if tool in self.fail:
            raise PermissionError("not allowed")
        deploy = deployment("/ready" if self.fixed else "/health", "2" if self.fixed else "1")
        pods = [pod(self.fixed)] + self.extra_pods
        results = {
            "list_workloads": {
                "deployments": [deploy],
                "pods": pods,
                "services": [{"metadata": {"name": "checkout", "uid": "service-uid"}}],
            },
            "get_deployment": deploy,
            "list_pods": {"pods": pods},
            "get_pod_events": {
                "events": [{"reason": "Unhealthy", "message": "Readiness probe failed: 404"}]
            },
            "get_pod_logs": {"logs": "readiness endpoint: /ready"},
            "get_service": {
                "metadata": {"name": "checkout", "uid": "service-uid"},
                "configuration": {"selector": {"app": "wrong"}},
                "config_hash": "service-config",
            },
            "get_endpoint_slices": {"slices": []},
        }
        return deepcopy(results[tool])

    async def apply_readiness_fix(self, proposal):
        if (
            self.fixed
            or proposal.uid != "deploy-uid"
            or proposal.resource_version != "1"
            or proposal.expires_at <= now()
        ):
            raise ValueError("conflict")
        self.writes += 1
        self.fixed = True


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        api_token="test-token-only-123",
        openai_api_key=None,
        embedding_model="",
        data_dir=tmp_path,
        runbook_dir=tmp_path / "runbooks",
        verification_timeout=1,
        reranker_cache=tmp_path / "no-reranker",
    )


@pytest.fixture
def emit():
    return AsyncMock()
