"""Build and close application dependencies once per server process."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite import AsyncSqliteStore
from qdrant_client import AsyncQdrantClient

from kube_agent.embeddings import LocalEmbeddings
from kube_agent.feedback import FeedbackService
from kube_agent.jobs import BackgroundWorker, JobQueue
from kube_agent.knowledge import Knowledge
from kube_agent.kubernetes import Kubernetes
from kube_agent.learning import IncidentIndexer
from kube_agent.models import BackgroundJob
from kube_agent.security import RateLimiter
from kube_agent.settings import Settings
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace
from kube_agent.vectors import VectorIndex


def build_lifespan(settings, kube, embeddings, reranker, vector_client):
    @asynccontextmanager
    async def lifespan(app):
        cfg = settings or Settings()
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        async with AsyncExitStack() as stack:
            repo = await Repository.open(cfg.data_dir / "app.sqlite")
            stack.push_async_callback(repo.close)
            await repo.cleanup(cfg.session_retention_days)
            saver = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(cfg.data_dir / "checkpoints.sqlite"))
            )
            store = await stack.enter_async_context(
                AsyncSqliteStore.from_conn_string(str(cfg.data_dir / "wiki.sqlite"))
            )
            await store.setup()
            actual_kube = kube
            startup_error = None
            if actual_kube is None:
                try:
                    actual_kube = await Kubernetes.connect(
                        cfg.kubeconfig, cfg.writer_kubeconfig, cfg.namespace
                    )
                    stack.push_async_callback(actual_kube.close)
                except Exception as exc:
                    startup_error = type(exc).__name__
            trace = Trace(cfg.data_dir / "traces" / "service.jsonl")
            client = None
            if cfg.langfuse_public_key and cfg.langfuse_secret_key:
                from langfuse import Langfuse

                client = Langfuse(
                    public_key=cfg.langfuse_public_key,
                    secret_key=cfg.langfuse_secret_key.get_secret_value(),
                    base_url=cfg.langfuse_base_url,
                )
            trace.client = client
            actual_embeddings = embeddings
            if actual_embeddings is None and cfg.embedding_model:
                try:
                    actual_embeddings = await asyncio.to_thread(
                        LocalEmbeddings, cfg.embedding_model, cfg.embedding_cache
                    )
                except Exception as exc:
                    await trace.record(
                        "retrieval_degraded", stage="local_embeddings", error=type(exc).__name__
                    )
            qdrant = vector_client or AsyncQdrantClient(url=cfg.qdrant_url, timeout=3)
            stack.push_async_callback(qdrant.close)
            vectors = VectorIndex(qdrant, getattr(actual_embeddings, "model", cfg.embedding_model))
            knowledge = Knowledge(repo, store, trace, actual_embeddings, reranker, vectors)
            if reranker is None:
                try:
                    from flashrank import Ranker

                    assets = await asyncio.to_thread(
                        lambda: list(cfg.reranker_cache.rglob("*.onnx"))
                    )
                    if assets:
                        knowledge.reranker = await asyncio.to_thread(
                            Ranker,
                            model_name="ms-marco-TinyBERT-L-2-v2",
                            cache_dir=str(cfg.reranker_cache),
                        )
                except Exception as exc:
                    await trace.record(
                        "retrieval_degraded", stage="reranker_startup", error=type(exc).__name__
                    )
            await knowledge.ingest_runbooks(cfg.runbook_dir)
            jobs = JobQueue(repo)
            indexer = IncidentIndexer(repo, knowledge, trace)
            feedback = FeedbackService(repo, jobs, client)
            for raw in await repo.all("incidents"):
                if raw.get("index_status") == "pending" and not await repo.get(
                    "jobs", f"incident:{raw['id']}"
                ):
                    await jobs.enqueue(
                        BackgroundJob(
                            id=f"incident:{raw['id']}",
                            kind="index_incident",
                            investigation_id=raw["id"],
                        )
                    )
            worker = BackgroundWorker(
                jobs,
                {"index_incident": indexer, "send_feedback": feedback.export},
                trace,
                poll_seconds=cfg.background_poll_seconds,
                timeout=cfg.background_job_timeout,
            )
            app.state.jobs, app.state.worker = jobs, worker
            app.state.feedback, app.state.langfuse = feedback, client
            app.state.cfg, app.state.repo = cfg, repo
            app.state.saver, app.state.knowledge = saver, knowledge
            app.state.kube, app.state.startup_error = actual_kube, startup_error
            app.state.active, app.state.locks = set(), set()
            app.state.limiter = RateLimiter()
            app.state.trace = trace
            app.state.trace_defaults = {
                "environment": "chat",
                "scenario": "interactive",
                "model_name": cfg.model_name,
            }
            await worker.start()
            try:
                yield
            finally:
                await worker.stop()
                if client:
                    await asyncio.to_thread(client.flush)

    return lifespan
