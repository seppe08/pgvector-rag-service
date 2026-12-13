import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from sqlalchemy import select

from app.db.models import Document
from app.db.session import AsyncSession, get_db

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

db_dependency = Depends(get_db)


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile, request: Request, db: AsyncSession = db_dependency
):
    """Upload a document for ingestion. The document will be processed asynchronously."""
    if not file.filename or not file.filename.endswith((".txt", ".md")):
        raise HTTPException(
            status_code=404, detail="Only text and markdown files are supported."
        )

    raw_bytes = await file.read()

    text = raw_bytes.decode("utf-8", errors="ignore")

    doc = Document(filename=file.filename, status="pending")

    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    # Enqueue background job in Redis via ARQ

    arq_pool = request.app.state.arq_pool

    await arq_pool.enqueue_job("ingest_document", str(doc.id), text)

    return {"document_id": str(doc.id), "filename": doc.filename, "status": doc.status}


@router.get("/{document_id}")
async def get_document_status(document_id: uuid.UUID, db: AsyncSession = db_dependency):
    """Get the status of a document ingestion job."""
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {
        "document_id": str(doc.id),
        "filename": doc.filename,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
        "created_at": doc.created_at.isoformat(),
    }
