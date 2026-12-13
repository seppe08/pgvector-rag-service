import asyncio

from sentence_transformers import SentenceTransformer

from app.core.config import settings

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

async def preload_model() -> None:
    """loads the model at startup without waiting for user to hit request."""
    await asyncio.to_thread(_get_model)

def chunk_text(
    text: str, chunk_size: int = settings.chunk_size, overlap: int = settings.overlap
) -> list[str]:
    """Split texts into overlapping character chunks."""
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += chunk_size - overlap

    return [c for c in chunks if c]  # Filter out empty chunks

async def get_embedding(text: str) -> list[float]:
    model = _get_model()

    vector = await asyncio.to_thread(model.encode, text, normalize_embeddings=True)

    return vector.tolist()
