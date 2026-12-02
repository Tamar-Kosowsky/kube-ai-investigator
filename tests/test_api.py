from conftest import FakeKube
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient
from test_workflow import ScriptedRuntime, scripted_investigator

from kube_agent.api import create_app


def test_http_auth_and_websocket_approval_flow(settings, monkeypatch):
    monkeypatch.setattr("kube_agent.workflow.investigate", scripted_investigator)
    settings.runbook_dir.mkdir()
    app = create_app(
        settings,
        kube=FakeKube(),
        runtime_factory=ScriptedRuntime,
        vector_client=AsyncQdrantClient(location=":memory:"),
    )
    headers = {"Authorization": f"Bearer {settings.api_token.get_secret_value()}"}
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.post("/sessions").status_code == 401
        session = client.post("/sessions", headers=headers).json()
        with client.websocket_connect(f"/sessions/{session['id']}/chat", headers=headers) as socket:
            assert socket.receive_json()["type"] == "session_ready"
            socket.send_json(
                {
                    "type": "user_message",
                    "text": "Why unhealthy?",
                    "target": {"kind": "deployment", "name": "checkout"},
                }
            )
            types = []
            while True:
                event = socket.receive_json()
                types.append(event["type"])
                assert "secret" not in str(event["data"])
                if event["type"] == "run_failed":
                    raise AssertionError(event)
                if event["type"] == "approval_required":
                    socket.send_json(
                        {
                            "type": "approval_decision",
                            "approved": False,
                            "proposal_id": event["data"]["proposal"]["id"],
                        }
                    )
                if event["type"] == "run_completed":
                    break
            assert "tool_started" in types and "diagnosis_ready" in types
            socket.send_json({"type": "close_session"})


def test_websocket_timeout_returns_bounded_failure(settings, monkeypatch):
    import asyncio

    timeout = asyncio.timeout

    def short_timeout(_duration):
        return timeout(0.01)

    monkeypatch.setattr("kube_agent.execution.asyncio.timeout", short_timeout)

    async def slow_investigator(*args, **kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr("kube_agent.workflow.investigate", slow_investigator)
    settings.investigation_timeout = 5
    settings.runbook_dir.mkdir()
    app = create_app(
        settings,
        kube=FakeKube(),
        runtime_factory=ScriptedRuntime,
        vector_client=AsyncQdrantClient(location=":memory:"),
    )
    headers = {"Authorization": f"Bearer {settings.api_token.get_secret_value()}"}
    with TestClient(app) as client:
        session = client.post("/sessions", headers=headers).json()
        with client.websocket_connect(f"/sessions/{session['id']}/chat", headers=headers) as socket:
            socket.receive_json()
            socket.send_json(
                {
                    "type": "user_message",
                    "text": "Why unhealthy?",
                    "target": {"kind": "deployment", "name": "checkout"},
                }
            )
            while True:
                event = socket.receive_json()
                if event["type"] == "run_failed":
                    assert event["data"]["diagnosis"]["status"] == "inconclusive"
                    assert event["data"]["diagnosis"]["limitations"] == ["TimeoutError"]
                    break
            socket.send_json({"type": "close_session"})
        assert app.state.active == set()


def test_middleware_limits_sessions_and_preserves_health(settings):
    settings.runbook_dir.mkdir()
    app = create_app(
        settings, kube=FakeKube(), vector_client=AsyncQdrantClient(location=":memory:")
    )
    headers = {"Authorization": f"Bearer {settings.api_token.get_secret_value()}"}
    with TestClient(app) as client:
        for _ in range(10):
            assert client.post("/sessions", headers=headers).status_code == 200
        limited = client.post("/sessions", headers=headers)
        assert limited.status_code == 429 and limited.headers["Retry-After"] == "60"
        assert client.get("/healthz").status_code == 200
        assert client.get("/knowledge").status_code == 401


def test_http_and_websocket_feedback_use_the_same_service(settings):
    settings.runbook_dir.mkdir()
    app = create_app(
        settings, kube=FakeKube(), vector_client=AsyncQdrantClient(location=":memory:")
    )
    headers = {"Authorization": f"Bearer {settings.api_token.get_secret_value()}"}
    with TestClient(app) as client:
        session = client.post("/sessions", headers=headers).json()
        other = client.post("/sessions", headers=headers).json()
        client.portal.call(
            app.state.repo.put,
            "investigations",
            "rated",
            {"id": "rated", "session_id": session["id"], "status": "completed"},
        )
        response = client.post(
            "/investigations/rated/feedback", headers=headers, json={"rating": "up"}
        )
        assert response.status_code == 202
        assert response.json()["value"] == 1
        with client.websocket_connect(f"/sessions/{session['id']}/chat", headers=headers) as socket:
            assert socket.receive_json()["type"] == "session_ready"
            socket.send_json({"type": "feedback", "investigation_id": "rated", "rating": "down"})
            event = socket.receive_json()
            assert event["type"] == "feedback_saved" and event["data"]["value"] == 0
            socket.send_json({"type": "close_session"})
        with client.websocket_connect(f"/sessions/{other['id']}/chat", headers=headers) as socket:
            socket.receive_json()
            socket.send_json({"type": "feedback", "investigation_id": "rated", "rating": "up"})
            assert socket.receive_json()["type"] == "error"
            socket.send_json({"type": "close_session"})
        stored = client.get("/investigations/rated/feedback", headers=headers).json()
        assert stored["value"] == 0 and stored["revision"] == 2
        assert client.portal.call(app.state.repo.all, "incidents") == []


def test_session_lookup_uses_the_session_service(settings):
    settings.runbook_dir.mkdir()
    app = create_app(
        settings, kube=FakeKube(), vector_client=AsyncQdrantClient(location=":memory:")
    )
    headers = {"Authorization": f"Bearer {settings.api_token.get_secret_value()}"}
    with TestClient(app) as client:
        session = client.post("/sessions", headers=headers).json()
        response = client.get(f"/sessions/{session['id']}", headers=headers)
        assert response.status_code == 200
        assert response.json()["id"] == session["id"]
        assert client.get("/sessions/missing", headers=headers).status_code == 404
        client.portal.call(
            app.state.repo.put, "sessions", session["id"], session | {"closed": True}
        )
        assert client.get(f"/sessions/{session['id']}", headers=headers).status_code == 409
