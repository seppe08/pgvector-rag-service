import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EvaluationRun
from app.db.session import get_db
from app.services.evaluator import run_evaluation

router = APIRouter(prefix="/v1/evaluate", tags=["Evaluation"])


class EvalRequest(BaseModel):
    mode: Literal["hybrid", "vector", "fts"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("")
async def trigger_evaluation(payload: EvalRequest, db: AsyncSession = Depends(get_db)):
    run = await run_evaluation(db, mode=payload.mode, top_k=payload.top_k)
    return {
        "run_id": str(run.id),
        "config": run.config,
        "mrr_at_k": run.mrr_at_k,
        "hit_rate_at_k": run.hit_rate_at_k,
        "p95_latency_ms": run.p95_latency_ms,
        "details": run.details,
    }


@router.get("")
async def list_evaluations(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(20)
    )
    runs = result.scalars().all()
    return [
        {
            "run_id": str(r.id),
            "config": r.config,
            "mrr_at_k": r.mrr_at_k,
            "hit_rate_at_k": r.hit_rate_at_k,
            "p95_latency_ms": r.p95_latency_ms,
            "created_at": r.created_at,
        }
        for r in runs
    ]


@router.get("/{run_id}")
async def get_evaluation(run_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(EvaluationRun).where(EvaluationRun.id == run_id))
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    return {
        "run_id": str(run.id),
        "config": run.config,
        "mrr_at_k": run.mrr_at_k,
        "hit_rate_at_k": run.hit_rate_at_k,
        "p95_latency_ms": run.p95_latency_ms,
        "details": run.details,
        "created_at": run.created_at,
    }
