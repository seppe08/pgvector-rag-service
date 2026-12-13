import uuid

from arq.connections import RedisSettings
from sqlalchemy import func, select

from app.core.config import settings
from app.db.models import Document, DocumentChunk
from app.db.session import AsyncSessionLocal
from app.services.ingestion import chunk_text, get_embedding


async def ingest_document(ctx: dict, document_id: str, text: str) -> dict:
    doc_uuid = uuid.UUID(document_id)

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(Document).where(Document.id == doc_uuid))
        doc = result.scalar_one_or_none()
        if not doc:
            return {"status": "not_found"}

        try:
            doc.status = "processing"
            await session.commit()

            chunks = chunk_text(text)
            for idx, content in enumerate(chunks):
                embedding = await get_embedding(content)
                session.add(
                    DocumentChunk(
                        document_id=doc.id,
                        chunk_index=idx,
                        content=content,
                        embedding=embedding,
                        search_vector=func.to_tsvector("english", content),
                    )
                )

            doc.status = "completed"
            doc.chunk_count = len(chunks)
            await session.commit()
            return {"status": "completed", "chunks": len(chunks)}

        except Exception as exc:
            await session.rollback()
            doc.status = "failed"
            await session.commit()
            raise exc  # noqa: TRY201


class WorkerSettings:
    functions = [ingest_document]  # noqa: RUF012
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
