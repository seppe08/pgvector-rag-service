import hashlib
import json
import time
from typing import Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.services.retrieval import retrieve_chunks

router = APIRouter(prefix="/v1/query", tags=["Query"])

CACHE_TTL_SECONDS = 300  # 5 minutes


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["What causes acid rain?"])
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "fts"] = "hybrid"


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    score: float
    content: str


class QueryResponse(BaseModel):
    query: str
    mode: str
    cached: bool
    latency_ms: float
    results: list[RetrievedChunk]


def _make_cache_key(payload: QueryRequest) -> str:
    normalized = f"{payload.mode}:{payload.top_k}:{payload.query.strip().lower()}"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"rag:query:{digest}"


@router.post("", response_model=QueryResponse)
async def query_documents(
    payload: QueryRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    start = time.perf_counter()
    redis_client = request.app.state.redis
    cache_key = _make_cache_key(payload)

    # 1. Check Redis cache
    cached_data = await redis_client.get(cache_key)
    if cached_data:
        results = [RetrievedChunk(**item) for item in json.loads(cached_data)]
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return QueryResponse(
            query=payload.query,
            mode=payload.mode,
            cached=True,
            latency_ms=latency_ms,
            results=results,
        )

    # 2. Cache miss: run retrieval against Postgres
    ranked = await retrieve_chunks(db, payload.query, top_k=payload.top_k, mode=payload.mode)
    results = [
        RetrievedChunk(
            chunk_id=str(chunk.id),
            document_id=str(chunk.document_id),
            chunk_index=chunk.chunk_index,
            score=score,
            content=chunk.content,
        )
        for chunk, score in ranked
    ]

    # 3. Store in Redis with TTL
    await redis_client.set(
        cache_key,
        json.dumps([r.model_dump() for r in results]),
        ex=CACHE_TTL_SECONDS,
    )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return QueryResponse(
        query=payload.query,
        mode=payload.mode,
        cached=False,
        latency_ms=latency_ms,
        results=results,
    )
