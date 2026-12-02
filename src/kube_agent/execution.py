"""Run or resume one investigation, independent from WebSocket parsing."""

import asyncio
import json
from contextlib import nullcontext

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from kube_agent.context import Budget, token_count
from kube_agent.guardrails import redact
from kube_agent.models import ClientMessage, Diagnosis, Observation, new_id
from kube_agent.prompts import SESSION_SUMMARY_PREFIX
from kube_agent.telemetry import Trace
from kube_agent.workflow import build_workflow


class InvestigationRunner:
    def __init__(self, app, session, emit, on_execution, trace_metadata=None):
        self.app, self.session, self.emit = app, session, emit
        self.on_execution = on_execution
        self.current_runtime = None
        self.trace_metadata = trace_metadata or app.state.trace_defaults

    async def execute(self, message: ClientMessage, resume=False):
        app, session, emit = self.app, self.session, self.emit
        session_id = session["id"]
        runtime_factory = app.state.runtime_factory
        cfg, repo = app.state.cfg, app.state.repo
        execution_id = new_id()
        self.on_execution(execution_id)
        if len(app.state.active) >= 4:
            await emit(
                "error",
                {"message": "Four investigations are already active. Try again shortly."},
            )
            return
        investigation_id = session["current_investigation"]
        app.state.active.add(investigation_id)
        record = await repo.get("investigations", investigation_id) or {}
        trace = Trace(cfg.data_dir / "traces" / f"{investigation_id}.jsonl")
        trace.set_metadata(self.trace_metadata)
        runtime = runtime_factory(
            settings=cfg,
            repo=repo,
            kube=app.state.kube,
            knowledge=app.state.knowledge,
            trace=trace,
            emit=emit,
            investigation_id=investigation_id,
            session=session,
            jobs=app.state.jobs,
            budget=Budget(cfg, record.get("budget")),
            observations=[Observation.model_validate(o) for o in record.get("observations", [])],
            facts=record.get("facts", {}),
            target=record.get("target", {}),
        )
        self.current_runtime = runtime
        runtime.trace.investigation_id = investigation_id
        observation_context = nullcontext()
        attributes_context = nullcontext()
        if app.state.langfuse:
            from langfuse import propagate_attributes
            from langfuse.langchain import CallbackHandler

            lf = app.state.langfuse
            runtime.callbacks = [CallbackHandler(public_key=cfg.langfuse_public_key)]
            runtime.trace.client = lf
            runtime.knowledge.trace.client = lf
            tags = [
                f"environment:{self.trace_metadata['environment']}",
                f"scenario:{self.trace_metadata['scenario']}",
                f"model_name:{self.trace_metadata['model_name']}",
            ]
            attributes_context = propagate_attributes(
                session_id=session_id,
                environment=self.trace_metadata["environment"],
                tags=tags,
                metadata=self.trace_metadata,
            )
            observation_context = lf.start_as_current_observation(
                name="investigation_execution",
                trace_context={"trace_id": lf.create_trace_id(seed=investigation_id)},
                input={
                    "session_id": session_id,
                    "investigation_id": investigation_id,
                    "message": message.model_dump(mode="json"),
                },
                metadata={"execution_id": execution_id, **self.trace_metadata},
            )
        graph = build_workflow(runtime, app.state.saver)
        config = {
            "configurable": {"thread_id": investigation_id},
            "recursion_limit": 60,
            "callbacks": runtime.callbacks,
            "run_name": "investigation",
            "metadata": {
                "langfuse_session_id": session_id,
                "investigation_id": investigation_id,
                "execution_id": execution_id,
            },
        }
        try:
            if not runtime.kube:
                raise RuntimeError("Kubernetes reader is unavailable")
            inputs = (
                Command(
                    resume=(
                        {"target": message.target.model_dump()}
                        if message.type == "clarification_answer" and message.target
                        else {"proposal_id": message.proposal_id, "approved": message.approved}
                    )
                )
                if resume
                else {
                    "question": message.text,
                    "target": message.target.model_dump() if message.target else {},
                }
            )
            # Approval pauses return immediately; waiting for a human consumes no execution task.
            async with asyncio.timeout(cfg.investigation_timeout + cfg.verification_timeout):
                with attributes_context:
                    with observation_context:
                        output = await graph.ainvoke(inputs, config=config)
            interrupts = output.get("__interrupt__", [])
            if interrupts:
                stored = await repo.get("investigations", investigation_id) or {}
                await repo.put(
                    "investigations",
                    investigation_id,
                    stored | {"status": "paused", "pending": interrupts[0].value},
                )
                for item in interrupts:
                    session["history"].append(
                        {"role": "assistant", "content": json.dumps(redact(item.value))}
                    )
                    await emit(item.value["type"], item.value)
            else:
                result = await repo.get("investigations", investigation_id) or {}
                answer = result.get("diagnosis", {}).get("root_cause", "Investigation completed.")
                session["history"].append({"role": "assistant", "content": answer})
                await emit("run_completed", {"investigation_id": investigation_id})
        except asyncio.CancelledError:
            await runtime.persist()
            stored = await repo.get("investigations", investigation_id) or {}
            await repo.put("investigations", investigation_id, stored | {"status": "interrupted"})
            raise
        except Exception as exc:
            await trace.record("execution_error", error=type(exc).__name__, message=str(exc)[:400])
            diagnosis = Diagnosis(
                status="inconclusive",
                category="unknown",
                findings=[],
                root_cause="The investigation could not gather enough reliable evidence.",
                recommended_action="Check the trace and service configuration, then start a new investigation.",
                limitations=[type(exc).__name__],
            )
            stored = await repo.get("investigations", investigation_id) or {}
            await repo.put(
                "investigations",
                investigation_id,
                stored | {"status": "failed", "diagnosis": diagnosis.model_dump()},
            )
            await emit("run_failed", {"diagnosis": diagnosis.model_dump()})
        finally:
            app.state.active.discard(investigation_id)
            await runtime.persist()
            if len(session["history"]) > 6 or token_count(session["history"]) > cfg.context_trigger:
                old = session["history"][:-6]
                session.setdefault("archived_history", []).extend(old)
                try:
                    session["summary"] = await runtime.summarize(
                        [HumanMessage(content=session.get("summary", ""))]
                        + [
                            HumanMessage(content=m["content"])
                            if m["role"] == "user"
                            else AIMessage(content=m["content"])
                            for m in old
                        ]
                    )
                except Exception:
                    session["summary"] = (
                        SESSION_SUMMARY_PREFIX
                        + session.get("summary", "")[-1000:]
                        + "\n"
                        + "\n".join(m["content"] for m in old if m["role"] == "user")[-1200:]
                    )
                session["history"] = session["history"][-6:]
                await emit(
                    "context_compacted",
                    {"scope": "session", "kept_messages": len(session["history"])},
                )
            await runtime.persist()
            await repo.put("sessions", session_id, session)
