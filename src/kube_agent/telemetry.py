"""Redact before model calls, local logs, WebSocket events, and cloud tracing."""

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path

from kube_agent.guardrails import redact
from kube_agent.models import now


class Trace:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = asyncio.Lock()
        self.client = None
        self.investigation_id = None
        self.metadata = {}

    def set_metadata(self, metadata):
        """Attach run labels to local events, Langfuse spans, and scores."""
        self.metadata = {
            key: str(metadata[key])
            for key in ("environment", "scenario", "model_name")
            if metadata.get(key)
        }

    async def record(self, kind: str, **data):
        line = json.dumps(
            redact(
                {
                    "timestamp": now().isoformat(),
                    "type": kind,
                    "trace_metadata": self.metadata,
                    **data,
                }
            ),
            default=str,
        )
        async with self.lock:
            await asyncio.to_thread(self._append, line)
        if self.client:
            try:
                with self.client.start_as_current_observation(
                    name=kind,
                    input=redact(data),
                    metadata={"local_trace": self.path.stem, **self.metadata},
                ):
                    pass
            except Exception:
                pass

    def observe(self, name, *, investigation_id=None, **kwargs):
        if not self.client:
            return nullcontext()
        kwargs = redact(kwargs)
        kwargs["metadata"] = {**self.metadata, **(kwargs.get("metadata") or {})}
        identity = investigation_id or self.investigation_id
        if identity and (investigation_id or not self.client.get_current_trace_id()):
            kwargs["trace_context"] = {"trace_id": self.client.create_trace_id(seed=identity)}
        return self.client.start_as_current_observation(name=name, **kwargs)

    async def metric(self, name, value):
        await self.record("metric", name=name, value=value)
        if self.client:
            try:
                trace_id = self.client.get_current_trace_id()
                if not trace_id and self.investigation_id:
                    trace_id = self.client.create_trace_id(seed=self.investigation_id)
                if trace_id:
                    self.client.create_score(
                        trace_id=trace_id,
                        observation_id=self.client.get_current_observation_id(),
                        name=name,
                        value=float(value),
                        data_type="NUMERIC",
                        environment=self.metadata.get("environment"),
                        metadata=self.metadata,
                    )
            except Exception:
                pass  # Local metrics remain available if telemetry is unavailable.

    def _append(self, line: str):
        with self.path.open("a") as stream:
            stream.write(line + "\n")
