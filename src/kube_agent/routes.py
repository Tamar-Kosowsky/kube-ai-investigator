"""Small HTTP routes; execution and WebSocket details live in their services."""

from fastapi import Depends, HTTPException, WebSocket

from kube_agent.chat import handle_chat
from kube_agent.guardrails import redact
from kube_agent.models import FeedbackRequest, new_id, now
from kube_agent.security import authenticate
from kube_agent.security import get_session as load_session


def register_routes(app):
    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/readyz", dependencies=[Depends(authenticate)])
    async def ready():
        if not app.state.kube:
            raise HTTPException(503, "Kubernetes reader is unavailable; check credentials")
        try:
            await app.state.kube.read("list_pods", {})
        except Exception as exc:
            raise HTTPException(503, "Kubernetes access check failed") from exc
        return {
            "status": "ok",
            "model_configured": bool(app.state.cfg.openai_api_key),
            "knowledge_chunks": len(app.state.knowledge.snapshot.chunks),
        }

    @app.post("/sessions", dependencies=[Depends(authenticate)])
    async def new_session():
        session = {
            "id": new_id(),
            "history": [],
            "summary": "",
            "closed": False,
            "last_active": now().isoformat(),
            "turns": 0,
            "current_investigation": None,
        }
        await app.state.repo.put("sessions", session["id"], session)
        return session

    @app.get("/sessions/{session_id}", dependencies=[Depends(authenticate)])
    async def get_session(session_id: str):
        return await load_session(app, session_id)

    @app.get("/investigations/{investigation_id}", dependencies=[Depends(authenticate)])
    async def get_investigation(investigation_id: str):
        record = await app.state.repo.get("investigations", investigation_id)
        if not record:
            raise HTTPException(404, "Investigation not found")
        return redact(record)

    @app.get("/knowledge/reviews", dependencies=[Depends(authenticate)])
    async def knowledge_reviews():
        return redact(await app.state.repo.all("knowledge_reviews"))

    @app.get("/knowledge", dependencies=[Depends(authenticate)])
    async def knowledge_status():
        return {
            "documents": [
                doc.model_dump(mode="json", exclude={"text", "before", "after"})
                for doc in app.state.knowledge.snapshot.documents.values()
            ],
            "chunks": len(app.state.knowledge.snapshot.chunks),
            "unavailable": sorted(app.state.knowledge.disabled),
        }

    @app.websocket("/sessions/{session_id}/chat")
    async def chat(websocket: WebSocket, session_id: str):
        await handle_chat(websocket, session_id)

    @app.post(
        "/investigations/{investigation_id}/feedback",
        status_code=202,
        dependencies=[Depends(authenticate)],
    )
    async def submit_feedback(investigation_id: str, request: FeedbackRequest):
        return await app.state.feedback.submit(investigation_id, request)

    @app.get("/investigations/{investigation_id}/feedback", dependencies=[Depends(authenticate)])
    async def read_feedback(investigation_id: str):
        value = await app.state.repo.get("feedback", investigation_id)
        if not value:
            raise HTTPException(404, "No feedback recorded")
        return value

    @app.get("/jobs/{job_id}", dependencies=[Depends(authenticate)])
    async def job_status(job_id: str):
        value = await app.state.repo.get("jobs", job_id)
        if not value:
            raise HTTPException(404, "Job not found")
        return value
