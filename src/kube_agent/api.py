"""Application factory: wire lifecycle, transport policy, and routes."""

import os

from fastapi import FastAPI

from kube_agent.agent import Runtime
from kube_agent.lifecycle import build_lifespan
from kube_agent.routes import register_routes
from kube_agent.security import RateLimitMiddleware


def create_app(
    settings=None,
    kube=None,
    embeddings=None,
    reranker=None,
    runtime_factory=Runtime,
    vector_client=None,
):
    app = FastAPI(
        title="Kubernetes AI Investigator",
        lifespan=build_lifespan(settings, kube, embeddings, reranker, vector_client),
    )
    app.state.runtime_factory = runtime_factory
    app.state.trace_defaults = {
        "environment": "chat",
        "scenario": "interactive",
        "model_name": getattr(settings, "model_name", os.getenv("MODEL_NAME", "gpt-6-luna")),
    }
    app.add_middleware(RateLimitMiddleware)
    register_routes(app)
    return app


app = create_app()
