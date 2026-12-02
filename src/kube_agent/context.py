"""Request-sized context, separate from the complete evidence ledger."""

import asyncio
import json
from time import monotonic

import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from kube_agent.guardrails import redact
from kube_agent.prompts import TRIMMED_CONTEXT_NOTICE, earlier_context
from kube_agent.settings import Settings


class LimitReached(RuntimeError):
    pass


def token_count(value) -> int:
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(json.dumps(value, default=str))) + 100
    except Exception:
        return len(json.dumps(value, default=str).encode()) + 100


def model_data(data: dict) -> dict:
    """A compact view only. Full source data remains in the immutable evidence ledger."""
    result = dict(data)
    if "passages" in data:
        result["passages"] = []
        for hit in data["passages"][:3]:
            chunk = hit["chunk"]
            metadata = chunk.get("metadata", {})
            result["passages"].append(
                {
                    "chunk": {
                        "id": chunk["id"],
                        "text": chunk["text"][:1600],
                        "metadata": {
                            k: metadata.get(k)
                            for k in (
                                "source_type",
                                "source_uri",
                                "source_version",
                                "observed_at",
                                "updated_at",
                                "last_reviewed_at",
                                "review",
                                "scope",
                            )
                        },
                    },
                    "applicability": hit["applicability"],
                    "warnings": hit.get("warnings", []),
                }
            )
    if len(data.get("logs", "")) > 2200:
        result["logs"] = data["logs"][:700] + "\n[context excerpt]\n" + data["logs"][-1400:]
        result["context_truncated"] = True
    return result


def model_observations(observations):
    return [
        o.model_dump(mode="json") | {"data": model_data(o.data)}
        for o in observations
        if o.tool != "list_workloads"
    ]


class Budget:
    def __init__(self, settings: Settings, used: dict | None = None):
        self.settings = settings
        self.used = {"models": 0, "tools": 0, "input_tokens": 0} | (used or {})
        self.lock = asyncio.Lock()
        self.started = monotonic()
        self.frozen_elapsed = None

    @property
    def elapsed(self):
        return (
            self.frozen_elapsed
            if self.frozen_elapsed is not None
            else self.used.get("active_seconds", 0) + monotonic() - self.started
        )

    def freeze(self):
        self.frozen_elapsed = self.elapsed

    def snapshot(self):
        return self.used | {"active_seconds": self.elapsed}

    async def take(self, kind: str, amount=1):
        async with self.lock:
            if self.elapsed > self.settings.investigation_timeout:
                raise LimitReached("Investigation active time limit reached")
            limits = {
                "models": self.settings.max_model_calls,
                "tools": self.settings.max_tool_calls,
                "input_tokens": self.settings.max_input_tokens,
            }
            if self.used[kind] + amount > limits[kind]:
                raise LimitReached(f"Investigation {kind} limit reached")
            self.used[kind] += amount

    async def take_model(self, input_tokens, *, reserve_models=0, reserve_tokens=0):
        """Charge one request atomically and leave capacity for the final review."""
        async with self.lock:
            if self.elapsed > self.settings.investigation_timeout:
                raise LimitReached("Investigation active time limit reached")
            if self.used["models"] + 1 > self.settings.max_model_calls - reserve_models:
                raise LimitReached("Model budget reserved for final review")
            if (
                self.used["input_tokens"] + input_tokens
                > self.settings.max_input_tokens - reserve_tokens
            ):
                raise LimitReached("Input budget reserved for final review")
            self.used["models"] += 1
            self.used["input_tokens"] += input_tokens


def message_units(messages):
    """Never remove a tool response without the assistant tool call (or vice versa)."""
    units, index = [], 0
    while index < len(messages):
        message = messages[index]
        if isinstance(message, ToolMessage):
            index += 1  # Orphan tool responses must not enter a new request.
            continue
        unit = [message]
        index += 1
        if isinstance(message, AIMessage) and message.tool_calls:
            while index < len(messages) and isinstance(messages[index], ToolMessage):
                unit.append(messages[index])
                index += 1
            expected = {call["id"] for call in message.tool_calls}
            if expected != {m.tool_call_id for m in unit[1:]}:
                continue
        units.append(unit)
    return units


class ContextManager:
    def __init__(self, settings, trace, emit, summarize=None):
        self.settings, self.trace, self.emit = settings, trace, emit
        self.summarize = summarize
        self.summary_used = False
        self.lock = asyncio.Lock()

    async def prepare(self, messages, tools=None):
        messages = [m.model_copy(update={"content": redact(m.content)}) for m in messages]
        for index, message in enumerate(messages):
            if isinstance(message, ToolMessage) and isinstance(message.content, str):
                try:
                    value = json.loads(message.content)
                    if isinstance(value, dict) and isinstance(value.get("data"), dict):
                        value["data"] = model_data(value["data"])
                        messages[index] = message.model_copy(update={"content": json.dumps(value)})
                except (ValueError, TypeError):
                    pass
        before = token_count([m.model_dump() for m in messages]) + token_count(tools or [])
        if before <= self.settings.context_trigger:
            return messages
        systems = [m for m in messages if isinstance(m, SystemMessage)]
        units = message_units([m for m in messages if not isinstance(m, SystemMessage)])
        if not units:
            raise LimitReached("The fixed prompt and tool schemas exceed the context budget")
        # Keep at most three recent user turns, then trim whole units to the target.
        user_starts = [i for i, unit in enumerate(units) if isinstance(unit[0], HumanMessage)]
        cut = user_starts[-3] if len(user_starts) >= 3 else 0
        dropped, kept = units[:cut], units[cut:]

        def size(parts):
            return token_count(
                [m.model_dump() for m in systems + [m for u in parts for m in u]]
            ) + token_count(tools or [])

        while len(kept) > 1 and size(kept) > self.settings.context_target - 700:
            # Never remove the current user request. Older tool units can be removed whole.
            if isinstance(kept[0][0], HumanMessage) and not any(
                isinstance(u[0], HumanMessage) for u in kept[1:]
            ):
                if len(kept) > 2:
                    dropped.append(kept.pop(1))
                    continue
                break
            dropped.append(kept.pop(0))
        summary = TRIMMED_CONTEXT_NOTICE
        async with self.lock:
            if dropped and self.summarize and not self.summary_used:
                self.summary_used = True
                try:
                    summary = await self.summarize([m for unit in dropped for m in unit])
                except Exception:
                    pass  # Deterministic trimming is always available.
        compact = systems + [HumanMessage(content=earlier_context(summary))]
        compact += [m for unit in kept for m in unit]
        after = token_count([m.model_dump() for m in compact]) + token_count(tools or [])
        if after > self.settings.context_limit:
            raise LimitReached("Current request cannot fit without losing essential context")
        await self.trace.record(
            "context_compacted", before=before, after=after, removed_units=len(dropped)
        )
        await self.trace.metric("context_compaction_ratio", (before - after) / before)
        await self.trace.metric("context_tokens_saved", before - after)
        await self.emit("context_compacted", {"before_tokens": before, "after_tokens": after})
        return compact
