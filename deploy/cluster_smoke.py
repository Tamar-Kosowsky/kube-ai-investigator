"""Real API and executor integration. No LLM; never reported as model evaluation."""

import asyncio
import json
import tempfile
from datetime import timedelta
from pathlib import Path

import yaml

from kube_agent.kubernetes import Kubernetes
from kube_agent.models import Proposal, now


async def run():
    root = Path(".credentials")
    host = yaml.safe_load((root / "admin-host.yaml").read_text())["clusters"][0]["cluster"][
        "server"
    ]
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for name in ("reader", "writer"):
            document = yaml.safe_load((root / f"{name}.yaml").read_text())
            document["clusters"][0]["cluster"]["server"] = host
            path = Path(directory) / f"{name}.yaml"
            path.write_text(json.dumps(document))
            paths.append(path)
        kube = await Kubernetes.connect(*paths, "agent-demo")
        try:
            initial = await kube.read("get_deployment", {"name": "checkout"})
            meta = initial["metadata"]
            proposal = Proposal(
                deployment="checkout",
                uid=meta["uid"],
                resource_version=meta["resourceVersion"],
                expires_at=now() + timedelta(minutes=5),
            )
            await kube.apply_readiness_fix(proposal)
            for _ in range(40):
                deployment = await kube.read("get_deployment", {"name": "checkout"})
                pods = await kube.read("list_pods", {"label_selector": "app=checkout"})
                if (
                    deployment["status"].get("readyReplicas", 0)
                    and pods["pods"]
                    and all(
                        any(
                            c["type"] == "Ready" and c["status"] == "True"
                            for c in p["status"].get("conditions", [])
                        )
                        for p in pods["pods"]
                        if not p["metadata"].get("deletionTimestamp")
                    )
                ):
                    break
                await asyncio.sleep(2)
            else:
                raise AssertionError("Recovery not verified")
            try:
                await kube.apply_readiness_fix(proposal)
            except ValueError:
                pass
            else:
                raise AssertionError("Stale proposal was not rejected")
            result = {
                "mode": "real_cluster_no_llm",
                "readiness_fix": "verified",
                "stale_proposal": "rejected",
                "generation_before": meta["generation"],
                "generation_after": deployment["metadata"]["generation"],
            }
            await asyncio.to_thread(Path("data").mkdir, exist_ok=True)
            await asyncio.to_thread(
                Path("data/cluster-smoke.json").write_text, json.dumps(result, indent=2)
            )
            print(json.dumps(result))
        finally:
            await kube.close()


if __name__ == "__main__":
    asyncio.run(run())
