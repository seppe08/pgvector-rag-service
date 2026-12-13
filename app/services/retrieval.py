from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunk
from app.services.ingestion import get_embedding


async def vector_search(
    db: AsyncSession, query_embedding: list[float], limit: int = 20
) -> list[DocumentChunk]:
    stmt = (
        select(DocumentChunk)
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(limit)
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def fts_search(
    db: AsyncSession, query: str, limit: int = 20
) -> list[DocumentChunk]:
    ts_query = func.plainto_tsquery("english", query)
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.search_vector.op("@@")(ts_query))
        .order_by(func.ts_rank(DocumentChunk.search_vector, ts_query).desc())
        .limit(limit)
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


def reciprocal_rank_fusion(
    ranked_lists: list[list[DocumentChunk]], k: int = 60, top_k: int = 5
) -> list[tuple[DocumentChunk, float]]:
    scores: dict[str, float] = {}
    chunk_map: dict[str, DocumentChunk] = {}

    for chunks in ranked_lists:
        for rank, chunk in enumerate(chunks, start=1):
            cid = str(chunk.id)
            chunk_map[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))

    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[
        :top_k
    ]
    return [(chunk_map[cid], round(scores[cid], 6)) for cid in sorted_ids]


async def retrieve_chunks(
    db: AsyncSession, query: str, top_k: int = 5, mode: str = "hybrid"
) -> list[tuple[DocumentChunk, float]]:
    if mode == "fts":
        fts_results = await fts_search(db, query, limit=top_k)
        return [
            (chunk, round(1.0 / (60 + i), 6))
            for i, chunk in enumerate(fts_results, start=1)
        ]

    query_embedding = await get_embedding(query)

    if mode == "vector":
        vec_results = await vector_search(db, query_embedding, limit=top_k)
        return [
            (chunk, round(1.0 / (60 + i), 6))
            for i, chunk in enumerate(vec_results, start=1)
        ]

    # Default: hybrid (Vector + FTS fused via RRF)
    vec_results = await vector_search(db, query_embedding, limit=top_k * 3)
    fts_results = await fts_search(db, query, limit=top_k * 3)
    return reciprocal_rank_fusion([vec_results, fts_results], top_k=top_k)
