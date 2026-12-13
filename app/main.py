from contextlib import asynccontextmanager

import redis.asyncio as redis
from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI

from app.api.routes.documents import router as documents_router
from app.api.routes.evaluate import router as evaluate_router
from app.api.routes.query import router as query_router
from app.core.config import settings
from app.services.ingestion import preload_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    app.state.redis = redis.from_url(settings.redis_url, decode_responses=True)
    await preload_model()
    yield
    await app.state.redis.close()
    await app.state.arq_pool.close()


app = FastAPI(title=settings.project_name, version="0.1.0", lifespan=lifespan)
app.include_router(documents_router)
app.include_router(query_router)
app.include_router(evaluate_router)


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": settings.project_name}
