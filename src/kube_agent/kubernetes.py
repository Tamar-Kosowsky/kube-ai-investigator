"""Read-only projections and one fixed, version-checked write operation."""

import asyncio
from pathlib import Path

from kubernetes_asyncio import client, config

from kube_agent.guardrails import validate_name
from kube_agent.knowledge import digest
from kube_agent.models import Proposal
from kube_agent.remediation_guards import validate_write_access, validate_write_target


def metadata(raw):
    return {
        key: raw.get("metadata", {}).get(key)
        for key in ("name", "uid", "resourceVersion", "generation", "labels", "ownerReferences")
    }


def deployment(raw):
    spec = raw.get("spec", {})
    template = spec.get("template", {})
    containers = []
    for container in template.get("spec", {}).get("containers", []):
        containers.append(
            {key: container.get(key) for key in ("name", "image", "ports", "readinessProbe")}
            | {
                "envReferences": [
                    {"name": e["name"], "valueFrom": e.get("valueFrom")}
                    for e in container.get("env", [])
                ],
                "envFrom": container.get("envFrom", []),
            }
        )
    configuration = {
        "containers": containers,
        "labels": template.get("metadata", {}).get("labels", {}),
    }
    return {
        "metadata": metadata(raw),
        "desired_replicas": spec.get("replicas", 1),
        "configuration": configuration,
        "status": raw.get("status", {}),
        "config_hash": digest(configuration),
    }


def pod(raw):
    return {
        "metadata": metadata(raw),
        "status": raw.get("status", {}),
        "containers": [
            {key: c.get(key) for key in ("name", "image", "readinessProbe", "ports")}
            for c in raw.get("spec", {}).get("containers", [])
        ],
    }


def service(raw):
    spec = {key: raw.get("spec", {}).get(key) for key in ("selector", "ports", "type")}
    return {"metadata": metadata(raw), "configuration": spec, "config_hash": digest(spec)}


class Kubernetes:
    def __init__(self, api: client.ApiClient, namespace: str, writer=None):
        self.api, self.namespace, self.writer = api, namespace, writer
        self.core, self.apps = client.CoreV1Api(api), client.AppsV1Api(api)
        self.discovery = client.DiscoveryV1Api(api)

    @classmethod
    async def connect(cls, reader_path: Path, writer_path: Path, namespace: str):
        reader = await config.new_client_from_config(config_file=str(reader_path))
        writer = (
            await config.new_client_from_config(config_file=str(writer_path))
            if await asyncio.to_thread(writer_path.exists)
            else None
        )
        return cls(reader, namespace, writer)

    async def close(self):
        await self.api.close()
        if self.writer:
            await self.writer.close()

    def serialize(self, value):
        return self.api.sanitize_for_serialization(value)

    async def read(self, tool: str, arguments: dict):
        for field in ("name", "pod_name", "service_name", "container"):
            if arguments.get(field):
                validate_name(arguments[field])
        ns = self.namespace
        match tool:
            case "list_workloads":
                pods = await self.core.list_namespaced_pod(ns, limit=50, _request_timeout=10)
                deployments = await self.apps.list_namespaced_deployment(
                    ns, limit=50, _request_timeout=10
                )
                services = await self.core.list_namespaced_service(
                    ns, limit=50, _request_timeout=10
                )
                return {
                    "pods": [pod(self.serialize(p)) for p in pods.items],
                    "deployments": [deployment(self.serialize(d)) for d in deployments.items],
                    "services": [service(self.serialize(s)) for s in services.items],
                    "truncated": any(x.metadata._continue for x in (pods, deployments, services)),
                }
            case "get_deployment":
                return deployment(
                    self.serialize(
                        await self.apps.read_namespaced_deployment(
                            arguments["name"], ns, _request_timeout=10
                        )
                    )
                )
            case "get_pod":
                return pod(
                    self.serialize(
                        await self.core.read_namespaced_pod(
                            arguments["name"], ns, _request_timeout=10
                        )
                    )
                )
            case "list_pods":
                selector = arguments.get("label_selector", "")
                if len(selector) > 256:
                    raise ValueError("Selector is too long")
                result = await self.core.list_namespaced_pod(
                    ns, label_selector=selector, limit=50, _request_timeout=10
                )
                return {
                    "pods": [pod(self.serialize(p)) for p in result.items],
                    "truncated": bool(result.metadata._continue),
                }
            case "get_pod_events":
                target = await self.core.read_namespaced_pod(
                    arguments["pod_name"], ns, _request_timeout=10
                )
                events = await self.core.list_namespaced_event(
                    ns,
                    field_selector=f"involvedObject.uid={target.metadata.uid}",
                    limit=40,
                    _request_timeout=10,
                )
                return {
                    "pod_uid": target.metadata.uid,
                    "events": [
                        {
                            "reason": e.reason,
                            "message": e.message,
                            "last_timestamp": str(e.last_timestamp),
                            "count": e.count,
                        }
                        for e in events.items
                    ],
                }
            case "get_pod_logs":
                text = await self.core.read_namespaced_pod_log(
                    arguments["pod_name"],
                    ns,
                    container=arguments.get("container"),
                    previous=arguments.get("previous", False),
                    tail_lines=60,
                    limit_bytes=6000,
                    _request_timeout=10,
                )
                return {"logs": text, "truncated": len(text.encode()) >= 6000}
            case "get_service":
                return service(
                    self.serialize(
                        await self.core.read_namespaced_service(
                            arguments["name"], ns, _request_timeout=10
                        )
                    )
                )
            case "get_endpoint_slices":
                result = await self.discovery.list_namespaced_endpoint_slice(
                    ns,
                    label_selector=f"kubernetes.io/service-name={arguments['service_name']}",
                    limit=30,
                    _request_timeout=10,
                )
                return {
                    "slices": [
                        {
                            "metadata": metadata(self.serialize(s)),
                            "endpoints": self.serialize(s).get("endpoints", []),
                            "ports": self.serialize(s).get("ports", []),
                        }
                        for s in result.items
                    ]
                }
            case _:
                raise ValueError("Operation is not allowed")

    async def apply_readiness_fix(self, proposal: Proposal):
        validate_write_access(proposal, self.writer)
        api = client.AppsV1Api(self.writer)
        current = self.serialize(
            await api.read_namespaced_deployment("checkout", self.namespace, _request_timeout=10)
        )
        validate_write_target(proposal, current)
        path = "/spec/template/spec/containers/0/readinessProbe/httpGet/path"
        patch = [
            {"op": "test", "path": "/metadata/uid", "value": proposal.uid},
            {"op": "test", "path": "/metadata/resourceVersion", "value": proposal.resource_version},
            {"op": "test", "path": path, "value": "/health"},
            {"op": "replace", "path": path, "value": "/ready"},
        ]
        await api.patch_namespaced_deployment(
            "checkout",
            self.namespace,
            patch,
            _content_type="application/json-patch+json",
            _request_timeout=10,
        )
