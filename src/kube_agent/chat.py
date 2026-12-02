"""WebSocket protocol, ordered progress events, and conversation controls."""

import asyncio
import json

from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from kube_agent.execution import InvestigationRunner
from kube_agent.guardrails import INJECTION, redact
from kube_agent.models import ClientMessage, FeedbackRequest, StreamEvent, new_id, now
from kube_agent.security import get_session, is_allowed

EVALUATION_SCENARIOS = {"readiness", "missing-config", "service-selector", "healthy"}


async def handle_chat(websocket: WebSocket, session_id: str):
    app = websocket.app
    if not is_allowed(app, websocket.headers.get("authorization")):
        await websocket.close(code=1008)
        return
    try:
        session = await get_session(app, session_id)
    except HTTPException:
        await websocket.close(code=1008, reason="Session unavailable")
        return
    if session_id in app.state.locks:
        await websocket.close(code=1008, reason="This session is already connected")
        return
    app.state.locks.add(session_id)
    await websocket.accept()
    queue = asyncio.Queue(maxsize=64)
    sequence = 0
    execution_id = new_id()
    task = None

    async def emit(kind, data):
        nonlocal sequence
        sequence += 1
        event = StreamEvent(
            session_id=session_id,
            investigation_id=session.get("current_investigation"),
            execution_id=execution_id,
            sequence=sequence,
            type=kind,
            data=redact(data),
        )
        await asyncio.wait_for(queue.put(event.model_dump(mode="json")), timeout=10)

    async def send_events():
        while True:
            await websocket.send_json(await queue.get())

    sender = asyncio.create_task(send_events())

    def on_execution(value):
        nonlocal execution_id
        execution_id = value

    defaults = app.state.trace_defaults
    scenario = websocket.query_params.get("scenario", "interactive")
    if scenario not in EVALUATION_SCENARIOS | {"interactive"}:
        scenario = "interactive"
    environment = "chat"
    if (
        websocket.query_params.get("environment") == "live_eval"
        and scenario in EVALUATION_SCENARIOS
    ):
        environment = "live_eval"
    trace_metadata = defaults | {"environment": environment, "scenario": scenario}
    runner = InvestigationRunner(app, session, emit, on_execution, trace_metadata)
    try:
        await emit("session_ready", {"session_id": session_id})
        if session.get("current_investigation"):
            current = await app.state.repo.get("investigations", session["current_investigation"])
            if current and current.get("status") == "paused":
                await emit(current["pending"]["type"], current["pending"])
            elif current and current.get("status") == "interrupted":
                await emit(
                    "error",
                    {
                        "message": "Previous execution was interrupted. Start a new investigation; no write will replay."
                    },
                )
        while True:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=1800)
            if len(raw.encode()) > 8192 or not app.state.limiter.check(f"ws:{session_id}", 30):
                await emit("error", {"message": "Message size or rate limit exceeded"})
                continue
            try:
                message = ClientMessage.model_validate_json(raw)
                message.text = redact(message.text)
            except ValidationError:
                await emit("error", {"message": "Invalid message format"})
                continue
            session["last_active"] = now().isoformat()
            if message.type == "cancel":
                if task and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                await emit("cancelled", {})
                continue
            if message.type == "close_session":
                session["closed"] = True
                await app.state.repo.put("sessions", session_id, session)
                break
            if message.type == "feedback":
                if not message.investigation_id or not message.rating:
                    await emit(
                        "error", {"message": "Feedback needs an investigation ID and rating."}
                    )
                    continue
                try:
                    feedback = await app.state.feedback.submit(
                        message.investigation_id,
                        FeedbackRequest(rating=message.rating, comment=message.comment),
                        session_id=session_id,
                    )
                    await emit("feedback_saved", feedback)
                except HTTPException as exc:
                    await emit("error", {"message": exc.detail})
                continue
            if task and not task.done():
                current = await app.state.repo.get(
                    "investigations", session.get("current_investigation", "")
                )
                if current and current.get("status") in {"paused", "completed", "failed"}:
                    await task
                else:
                    await emit(
                        "error", {"message": "An investigation is running. Wait or cancel it."}
                    )
                    continue
            if message.type == "user_message":
                if not message.text.strip() or session["turns"] >= 40:
                    await emit(
                        "error",
                        {"message": "Enter a question, or start a new session after 40 turns."},
                    )
                    continue
                if not app.state.limiter.check("investigation_starts", 10):
                    await emit("error", {"message": "Investigation start rate limit reached"})
                    continue
                if INJECTION.search(message.text):
                    await emit(
                        "input_warning",
                        {
                            "message": "Instructions cannot change permissions. I will only investigate authorized resources."
                        },
                    )
                session["turns"] += 1
                session["history"].append({"role": "user", "content": redact(message.text)})
                # An explicit target is strongest. A previous target is reused only for clear references.
                if not message.target and any(
                    word in message.text.lower()
                    for word in (
                        "this pod",
                        "that pod",
                        "it healthy",
                        "same service",
                        "same deployment",
                    )
                ):
                    from kube_agent.models import Target

                    if session.get("selected_target"):
                        message.target = Target.model_validate(session["selected_target"])
                session["current_investigation"] = new_id()
                await app.state.repo.put("sessions", session_id, session)
                task = asyncio.create_task(runner.execute(message))
            else:
                current = await app.state.repo.get(
                    "investigations", session.get("current_investigation", "")
                )
                expected = (
                    "clarification_required"
                    if message.type == "clarification_answer"
                    else "approval_required"
                )
                if (
                    not current
                    or current.get("status") != "paused"
                    or current.get("pending", {}).get("type") != expected
                ):
                    await emit("error", {"message": "There is no matching pending question."})
                    continue
                if expected == "clarification_required" and not message.target:
                    await emit("error", {"message": "Choose a target kind and name."})
                    continue
                session["history"].append(
                    {
                        "role": "user",
                        "content": json.dumps(redact(message.model_dump(mode="json"))),
                    }
                )
                task = asyncio.create_task(runner.execute(message, resume=True))
    except (WebSocketDisconnect, TimeoutError):
        pass
    finally:
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if session["closed"] and runner.current_runtime:
            record = (
                await app.state.repo.get("investigations", runner.current_runtime.investigation_id)
                or {}
            )
            if record.get("pending", {}).get("proposal"):
                proposal = record["pending"]["proposal"] | {"state": "rejected"}
                await app.state.repo.put("proposals", proposal["id"], proposal)
        await app.state.repo.put("sessions", session_id, session)
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
        app.state.locks.discard(session_id)
