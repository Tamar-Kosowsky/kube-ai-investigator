"""Small durable JSON repository; each update commits before returning."""

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import aiosqlite

from kube_agent.models import now


class Repository:
    def __init__(self, connection: aiosqlite.Connection):
        self.db = connection
        self.lock = asyncio.Lock()

    @classmethod
    async def open(cls, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        db = await aiosqlite.connect(path)
        await db.execute("PRAGMA journal_mode=WAL")
        await db.execute(
            "CREATE TABLE IF NOT EXISTS records "
            "(collection TEXT, key TEXT, value TEXT, updated TEXT, PRIMARY KEY(collection,key))"
        )
        await db.commit()
        return cls(db)

    async def put(self, collection: str, key: str, value: dict[str, Any]):
        await self.put_many([(collection, key, value)])

    async def put_many(self, entries):
        """Commit an incident and its job together; all repository access shares this lock."""
        async with self.lock:
            try:
                await self.db.execute("BEGIN IMMEDIATE")
                for collection, key, value in entries:
                    await self.db.execute(
                        "INSERT INTO records VALUES (?,?,?,?) ON CONFLICT(collection,key) "
                        "DO UPDATE SET value=excluded.value, updated=excluded.updated",
                        (collection, key, json.dumps(value), now().isoformat()),
                    )
                await self.db.commit()
            except BaseException:
                await self.db.rollback()
                raise

    async def merge(self, collection, key, updates, *, expected=None):
        """Atomically update top-level fields, optionally checking a revision."""
        async with self.lock:
            async with self.db.execute(
                "SELECT value FROM records WHERE collection=? AND key=?", (collection, key)
            ) as cursor:
                row = await cursor.fetchone()
            current = json.loads(row[0]) if row else {}
            if expected and any(current.get(k) != v for k, v in expected.items()):
                return None
            value = current | updates
            try:
                await self.db.execute(
                    "INSERT INTO records VALUES (?,?,?,?) ON CONFLICT(collection,key) "
                    "DO UPDATE SET value=excluded.value, updated=excluded.updated",
                    (collection, key, json.dumps(value), now().isoformat()),
                )
                await self.db.commit()
            except BaseException:
                await self.db.rollback()
                raise
            return value

    async def get(self, collection: str, key: str) -> dict[str, Any] | None:
        async with (
            self.lock,
            self.db.execute(
                "SELECT value FROM records WHERE collection=? AND key=?", (collection, key)
            ) as cursor,
        ):
            row = await cursor.fetchone()
        return json.loads(row[0]) if row else None

    async def all(self, collection: str) -> list[dict[str, Any]]:
        async with (
            self.lock,
            self.db.execute(
                "SELECT value FROM records WHERE collection=? ORDER BY updated DESC", (collection,)
            ) as cursor,
        ):
            rows = await cursor.fetchall()
        return [json.loads(row[0]) for row in rows]

    async def delete(self, collection: str, key: str):
        async with self.lock:
            await self.db.execute(
                "DELETE FROM records WHERE collection=? AND key=?", (collection, key)
            )
            await self.db.commit()

    async def cleanup(self, session_retention_days=30):
        cutoff = (now() - timedelta(days=session_retention_days)).isoformat()
        async with self.lock:
            await self.db.execute(
                "DELETE FROM records WHERE updated < ? AND collection IN "
                "('sessions','investigations','proposals')",
                (cutoff,),
            )
            await self.db.commit()

    async def close(self):
        await self.db.close()
