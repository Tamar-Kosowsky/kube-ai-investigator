"""Compare retrieval stages; real embeddings for hybrid results, never fake labels."""

import asyncio
import json
import os
from pathlib import Path

from flashrank import Ranker
from langgraph.store.sqlite import AsyncSqliteStore
from qdrant_client import AsyncQdrantClient

from kube_agent.embeddings import LocalEmbeddings
from kube_agent.knowledge import Knowledge
from kube_agent.storage import Repository
from kube_agent.telemetry import Trace
from kube_agent.vectors import VectorIndex


async def run():
    data = Path(os.getenv("DATA_DIR", "data"))
    repo = await Repository.open(data / "retrieval-eval.sqlite")
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    try:
        async with AsyncSqliteStore.from_conn_string(str(data / "retrieval-wiki.sqlite")) as store:
            await store.setup()
            ranker = await asyncio.to_thread(
                Ranker,
                model_name="ms-marco-TinyBERT-L-2-v2",
                cache_dir=os.getenv("RERANKER_CACHE", "/tmp/flashrank"),
            )
            embeddings = await asyncio.to_thread(
                LocalEmbeddings, cache=Path(os.getenv("EMBEDDING_CACHE", "/opt/fastembed"))
            )
            engine = Knowledge(
                repo,
                store,
                Trace(data / "retrieval-trace.jsonl"),
                embeddings,
                ranker,
                VectorIndex(qdrant, embeddings.model),
            )
            await engine.ingest_runbooks(Path(os.getenv("RUNBOOK_DIR", "runbooks")))
            queries = json.loads(
                await asyncio.to_thread(Path("evaluations/retrieval.json").read_text)
            )
            results = []
            for mode in ("bm25", "hybrid", "rerank"):
                rows = []
                for query in queries:
                    hits = await engine.search(
                        query["query"], {"cluster_id": "evaluation", "namespace": "demo"}, {}, mode
                    )
                    ids = [hit.chunk.document_id for hit in hits]
                    rows.append(
                        {
                            "query": query["query"],
                            "results": ids,
                            "hit_at_3": query["relevant"] in ids,
                            "reciprocal_rank": 1 / (ids.index(query["relevant"]) + 1)
                            if query["relevant"] in ids
                            else 0,
                        }
                    )
                results.append(
                    {
                        "mode": mode,
                        "recall_at_3": sum(r["hit_at_3"] for r in rows) / len(rows),
                        "mrr_at_3": sum(r["reciprocal_rank"] for r in rows) / len(rows),
                        "rows": rows,
                    }
                )
            (data / "retrieval-results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(results, indent=2))
    finally:
        await qdrant.close()
        await repo.close()


if __name__ == "__main__":
    asyncio.run(run())
