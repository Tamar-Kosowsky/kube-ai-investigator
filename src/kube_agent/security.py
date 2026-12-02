"""Transport policy and shared action limits for the single local operator."""

import hmac
from collections import defaultdict, deque
from datetime import datetime, timedelta
from time import monotonic

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

from kube_agent.models import now


class RateLimiter:
    def __init__(self):
        self.requests = defaultdict(deque)

    def check(self, key: str, maximum: int):
        queue = self.requests[key]
        current = monotonic()
        while queue and current - queue[0] >= 60:
            queue.popleft()
        if len(queue) >= maximum:
            return False
        queue.append(current)
        return True


def is_allowed(app, authorization):
    return bool(
        authorization
        and hmac.compare_digest(
            authorization, f"Bearer {app.state.cfg.api_token.get_secret_value()}"
        )
    )


async def authenticate(request: Request):
    if not is_allowed(request.app, request.headers.get("authorization")):
        raise HTTPException(401, "Invalid API token")


async def get_session(app, session_id):
    session = await app.state.repo.get("sessions", session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if session["closed"] or now() - datetime.fromisoformat(session["last_active"]) > timedelta(
        minutes=30
    ):
        raise HTTPException(409, "Session closed or idle timeout reached; start a new session")
    return session


class RateLimitMiddleware:
    """Pure ASGI preserves trace context and covers HTTP and WS handshakes.

    Frame frequency and investigation starts are action limits in the chat service:
    an established WebSocket does not create another HTTP request per message.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"} or scope.get("path") in {
            "/healthz",
            "/docs",
            "/openapi.json",
            "/redoc",
        }:
            return await self.app(scope, receive, send)
        app = scope["app"]
        authorization = dict(scope.get("headers", [])).get(b"authorization", b"").decode("latin-1")
        if not is_allowed(app, authorization):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008, "reason": "Invalid API token"})
            else:
                await JSONResponse({"detail": "Invalid API token"}, status_code=401)(
                    scope, receive, send
                )
            return
        # One configured API token represents one operator. Never use or log the raw token as a key.
        scope.setdefault("state", {})["operator_id"] = "local_operator"
        category, maximum = ("http", 120)
        if scope["type"] == "websocket":
            category, maximum = "connections", 10
        elif scope.get("method") == "POST" and scope.get("path") == "/sessions":
            category, maximum = "new_sessions", 10
        if not app.state.limiter.check(category, maximum):
            if scope["type"] == "websocket":
                await send(
                    {
                        "type": "websocket.close",
                        "code": 1013,
                        "reason": "Connection rate limit reached",
                    }
                )
            else:
                await JSONResponse(
                    {"detail": "Rate limit reached"}, status_code=429, headers={"Retry-After": "60"}
                )(scope, receive, send)
            return
        await self.app(scope, receive, send)
