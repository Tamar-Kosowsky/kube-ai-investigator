"""Qdrant owns vector storage and cosine search; callers own source validity."""

import hashlib
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import AsyncQdrantClient, models


def point_id(value: str) -> str:
    return str(uuid5(NAMESPACE_URL, value))


class VectorIndex:
    def __init__(self, client: AsyncQdrantClient, model: str):
        self.client = client
        suffix = hashlib.sha256(model.encode()).hexdigest()[:12]
        self.collection = f"knowledge_{suffix}"
        self.cache_collection = f"incident_hints_{suffix}"
        self.ready = set()

    async def ensure(self, collection: str, dimensions: int):
        if collection in self.ready:
            return
        if not await self.client.collection_exists(collection):
            await self.client.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=dimensions, distance=models.Distance.COSINE
                ),
            )
        self.ready.add(collection)

    async def cached_embedding(self, chunk_hash: str):
        if not await self.client.collection_exists(self.collection):
            return None
        points, _ = await self.client.scroll(
            self.collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunk_hash", match=models.MatchValue(value=chunk_hash)
                    )
                ]
            ),
            limit=1,
            with_vectors=True,
            with_payload=False,
        )
        return points[0].vector if points else None

    async def put_chunks(self, chunks, vectors):
        points = [
            models.PointStruct(
                id=point_id(c.id),
                vector=vectors[c.id],
                payload={
                    "chunk_id": c.id,
                    "chunk_hash": c.chunk_hash,
                    "document_id": c.document_id,
                    "source_version": c.source_version,
                    "source_type": c.source_type.value,
                    "scope": c.metadata.get("scope", {}),
                },
            )
            for c in chunks
            if c.id in vectors
        ]
        if not points:
            return
        await self.ensure(self.collection, len(points[0].vector))
        for start in range(0, len(points), 128):
            await self.client.upsert(self.collection, points=points[start : start + 128], wait=True)

    async def search(self, vector, eligible_ids, limit=5):
        if not eligible_ids or not await self.client.collection_exists(self.collection):
            return []
        # Exact active chunk IDs come from authorized source/version filtering. Stale
        # archived points cannot enter results, even when their vector similarity is high.
        result = await self.client.query_points(
            self.collection,
            query=vector,
            query_filter=models.Filter(
                must=[models.HasIdCondition(has_id=[point_id(i) for i in eligible_ids])]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [(p.payload["chunk_id"], p.score) for p in result.points]

    async def put_hint(self, identity, vector):
        await self.ensure(self.cache_collection, len(vector))
        await self.client.upsert(
            self.cache_collection,
            points=[
                models.PointStruct(
                    id=point_id(identity), vector=vector, payload={"incident_id": identity}
                )
            ],
            wait=True,
        )

    async def search_hints(self, vector, allowed, threshold):
        if not allowed or not await self.client.collection_exists(self.cache_collection):
            return []
        result = await self.client.query_points(
            self.cache_collection,
            query=vector,
            query_filter=models.Filter(
                must=[models.HasIdCondition(has_id=[point_id(i) for i in allowed])]
            ),
            limit=1,
            score_threshold=threshold,
            with_payload=True,
        )
        return [(p.payload["incident_id"], p.score) for p in result.points]

    async def delete_hint(self, identity):
        if await self.client.collection_exists(self.cache_collection):
            await self.client.delete(
                self.cache_collection,
                points_selector=models.PointIdsList(points=[point_id(identity)]),
                wait=True,
            )
