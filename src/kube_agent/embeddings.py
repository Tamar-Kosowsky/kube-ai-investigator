"""Local CPU embeddings. No API key, hosted inference, or per-token charge."""

import asyncio
import os
from pathlib import Path

from fastembed import TextEmbedding


class LocalEmbeddings:
    def __init__(
        self, model="BAAI/bge-small-en-v1.5", cache=Path("/opt/fastembed"), *, download=False
    ):
        self.model = model
        self.encoder = TextEmbedding(
            model_name=model, cache_dir=str(cache), local_files_only=not download, threads=2
        )
        self.lock = asyncio.Lock()

    async def aembed_query(self, query: str) -> list[float]:
        async with self.lock:
            return await asyncio.to_thread(
                lambda: next(iter(self.encoder.query_embed(query))).tolist()
            )

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        async with self.lock:
            return await asyncio.to_thread(lambda: [v.tolist() for v in self.encoder.embed(texts)])


if __name__ == "__main__":
    LocalEmbeddings(cache=Path(os.getenv("EMBEDDING_CACHE", "/opt/fastembed")), download=True)
    print("Local embedding assets are ready.")
