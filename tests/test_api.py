import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.db.session import get_db
from app.main import app


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value


async def override_get_db():
    yield AsyncMock()


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_query_cache_miss_then_hit():
    app.dependency_overrides[get_db] = override_get_db
    app.state.redis = FakeRedis()

    fake_chunk = SimpleNamespace(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=0,
        content="Sulfur dioxide and nitrogen oxides form acid rain.",
    )

    with patch("app.api.routes.query.retrieve_chunks", new=AsyncMock(return_value=[(fake_chunk, 0.032)])):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {"query": "What causes acid rain?", "top_k": 5, "mode": "hybrid"}

            # 1st call -> cache miss
            r1 = await client.post("/v1/query", json=payload)
            assert r1.status_code == 200
            assert r1.json()["cached"] is False
            assert len(r1.json()["results"]) == 1

            # 2nd call -> cache hit
            r2 = await client.post("/v1/query", json=payload)
            assert r2.status_code == 200
            assert r2.json()["cached"] is True
            assert r2.json()["results"] == r1.json()["results"]

    app.dependency_overrides.clear()
