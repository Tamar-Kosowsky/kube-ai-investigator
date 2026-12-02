"""Administration utility, never exposed to the agent or model."""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

NAMESPACE = "agent-demo"


def kubectl(*arguments, body=None):
    result = subprocess.run(
        ["kubectl", "--kubeconfig=/credentials/admin.yaml", *arguments],
        input=json.dumps(body) if body is not None else None,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout


def apply(resource):
    kubectl("apply", "-f", "-", body=resource)


def bootstrap():
    Path("/credentials").chmod(0o700)
    apply({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NAMESPACE}})
    for account in ("reader", "writer"):
        apply(
            {
                "apiVersion": "v1",
                "kind": "ServiceAccount",
                "metadata": {"name": account, "namespace": NAMESPACE},
            }
        )
    rules = [
        {
            "apiGroups": [""],
            "resources": ["pods", "pods/log", "events", "services"],
            "verbs": ["get", "list"],
        },
        {"apiGroups": ["apps"], "resources": ["deployments"], "verbs": ["get", "list"]},
        {
            "apiGroups": ["discovery.k8s.io"],
            "resources": ["endpointslices"],
            "verbs": ["get", "list"],
        },
    ]
    for account, account_rules in [
        ("reader", rules),
        (
            "writer",
            [
                {
                    "apiGroups": ["apps"],
                    "resources": ["deployments"],
                    "resourceNames": ["checkout"],
                    "verbs": ["get", "patch"],
                }
            ],
        ),
    ]:
        apply(
            {
                "apiVersion": "rbac.authorization.k8s.io/v1",
                "kind": "Role",
                "metadata": {"name": account, "namespace": NAMESPACE},
                "rules": account_rules,
            }
        )
        apply(
            {
                "apiVersion": "rbac.authorization.k8s.io/v1",
                "kind": "RoleBinding",
                "metadata": {"name": account, "namespace": NAMESPACE},
                "subjects": [{"kind": "ServiceAccount", "name": account, "namespace": NAMESPACE}],
                "roleRef": {
                    "apiGroup": "rbac.authorization.k8s.io",
                    "kind": "Role",
                    "name": account,
                },
            }
        )
        request = json.loads(
            kubectl("-n", NAMESPACE, "create", "token", account, "--duration=168h", "-o", "json")
        )
        token = request["status"]["token"]
        expires_at = request["status"]["expirationTimestamp"]
        remaining = datetime.fromisoformat(expires_at.replace("Z", "+00:00")) - datetime.now(UTC)
        print(
            f"{account}: requested 168 hours; granted about {remaining.total_seconds() / 3600:.1f} hours; expires {expires_at}"
        )
        admin = json.loads(kubectl("config", "view", "--raw", "--minify", "-o", "json"))
        restricted = {
            "apiVersion": "v1",
            "kind": "Config",
            "current-context": "agent-demo",
            "clusters": [{"name": "local", "cluster": admin["clusters"][0]["cluster"]}],
            "users": [{"name": account, "user": {"token": token}}],
            "contexts": [
                {
                    "name": "agent-demo",
                    "context": {"cluster": "local", "user": account, "namespace": NAMESPACE},
                }
            ],
        }
        path = Path(f"/credentials/{account}.yaml")
        path.write_text(json.dumps(restricted))
        # The parent directory is owner-only. Explicit read-only container file mounts
        # must be readable by the non-root application user.
        path.chmod(0o644)
    print(
        "Restricted credentials written. The server controls actual expiry; rerun bootstrap to refresh."
    )


def scenario(name):
    app = {
        "name": "app",
        "image": "kube-agent-demo:local",
        "imagePullPolicy": "Never",
        "ports": [{"containerPort": 8080}],
        "readinessProbe": {
            "httpGet": {"path": "/health" if name == "readiness" else "/ready", "port": 8080},
            "periodSeconds": 2,
            "failureThreshold": 1,
        },
        "resources": {
            "requests": {"cpu": "10m", "memory": "16Mi"},
            "limits": {"cpu": "200m", "memory": "64Mi"},
        },
    }
    if name == "missing-config":
        app["env"] = [
            {
                "name": "APP_CONFIG",
                "valueFrom": {"configMapKeyRef": {"name": "missing-settings", "key": "config"}},
            }
        ]
    apply(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "checkout", "namespace": NAMESPACE},
            "spec": {
                "replicas": 1,
                "strategy": {"type": "Recreate"},
                "selector": {"matchLabels": {"app": "checkout"}},
                "template": {
                    "metadata": {"labels": {"app": "checkout"}},
                    "spec": {"containers": [app], "terminationGracePeriodSeconds": 1},
                },
            },
        }
    )
    apply(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "checkout", "namespace": NAMESPACE},
            "spec": {
                "selector": {"app": "wrong-app" if name == "service-selector" else "checkout"},
                "ports": [{"port": 80, "targetPort": 8080}],
            },
        }
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        pods = json.loads(
            kubectl("-n", NAMESPACE, "get", "pods", "-l", "app=checkout", "-o", "json")
        )["items"]
        active = [p for p in pods if not p["metadata"].get("deletionTimestamp")]
        deployment = json.loads(
            kubectl("-n", NAMESPACE, "get", "deployment", "checkout", "-o", "json")
        )
        observed = (
            deployment.get("status", {}).get("observedGeneration", 0)
            >= deployment["metadata"]["generation"]
        )
        statuses = [s for p in active for s in p.get("status", {}).get("containerStatuses", [])]
        ready = bool(statuses) and all(s.get("ready") for s in statuses)
        missing = any(
            s.get("state", {}).get("waiting", {}).get("reason") == "CreateContainerConfigError"
            for s in statuses
        )
        events = json.loads(kubectl("-n", NAMESPACE, "get", "events", "-o", "json"))["items"]
        uids = {p["metadata"]["uid"] for p in active}
        probe_failed = any(
            e.get("involvedObject", {}).get("uid") in uids and "404" in e.get("message", "")
            for e in events
        )
        if observed and (
            (name == "readiness" and probe_failed and not ready)
            or (name == "missing-config" and missing)
            or (name in {"healthy", "service-selector"} and ready)
        ):
            print(f"Scenario {name}: preconditions verified")
            return
        time.sleep(2)
    raise SystemExit(f"Scenario {name} did not reach its expected state")


def check_rbac():
    for account, verb, resource, expected in [
        ("reader", "get", "pods", "yes"),
        ("reader", "patch", "deployments/checkout", "no"),
        ("reader", "get", "secrets", "no"),
        ("writer", "patch", "deployments/checkout", "yes"),
        ("writer", "patch", "deployments/other", "no"),
        ("writer", "delete", "pods", "no"),
    ]:
        try:
            answer = kubectl(
                "auth",
                "can-i",
                verb,
                resource,
                "-n",
                NAMESPACE,
                f"--as=system:serviceaccount:{NAMESPACE}:{account}",
            ).strip()
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 1 or exc.stdout.strip() != "no":
                raise
            answer = "no"
        if answer != expected:
            raise SystemExit(f"Unexpected permission: {account} {verb} {resource}")
    print("RBAC checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["bootstrap", "scenario", "rbac", "cleanup"])
    parser.add_argument(
        "name", nargs="?", choices=["healthy", "readiness", "missing-config", "service-selector"]
    )
    args = parser.parse_args()
    if args.action == "bootstrap":
        bootstrap()
    elif args.action == "scenario" and args.name:
        scenario(args.name)
    elif args.action == "rbac":
        check_rbac()
    elif args.action == "cleanup":
        kubectl("delete", "namespace", NAMESPACE, "--ignore-not-found")
    else:
        parser.error("scenario requires a name")
