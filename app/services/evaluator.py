import json
import math
import time
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EvaluationRun
from app.services.retrieval import retrieve_chunks

GOLDEN_SET_PATH = Path("eval_datasets/golden_set.json")


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = math.ceil((p / 100.0) * len(sorted_vals)) - 1
    return round(sorted_vals[max(0, idx)], 2)


async def run_evaluation(
    db: AsyncSession,
    mode: str = "hybrid",
    top_k: int = 5,
    dataset_path: Path = GOLDEN_SET_PATH,
) -> EvaluationRun:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    reciprocal_ranks: list[float] = []
    hits: int = 0
    latencies_ms: list[float] = []
    details: list[dict] = []

    for case in cases:
        start = time.perf_counter()
        ranked = await retrieve_chunks(db, case["query"], top_k=top_k, mode=mode)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        latencies_ms.append(elapsed_ms)

        expected = case["expected_substring"].lower()
        found_rank: int | None = None

        for rank, (chunk, _score) in enumerate(ranked, start=1):
            if expected in chunk.content.lower():
                found_rank = rank
                break

        rr = (1.0 / found_rank) if found_rank else 0.0
        reciprocal_ranks.append(rr)
        if found_rank:
            hits += 1

        details.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_substring": case["expected_substring"],
                "found_rank": found_rank,
                "reciprocal_rank": round(rr, 4),
                "latency_ms": elapsed_ms,
            }
        )

    total = len(cases) or 1
    mrr = round(sum(reciprocal_ranks) / total, 4)
    hit_rate = round(hits / total, 4)
    p95 = _percentile(latencies_ms, 95)

    eval_run = EvaluationRun(
        config={"mode": mode, "top_k": top_k, "total_cases": len(cases)},
        mrr_at_k=mrr,
        hit_rate_at_k=hit_rate,
        p95_latency_ms=p95,
        details={"cases": details},
    )
    db.add(eval_run)
    await db.commit()
    await db.refresh(eval_run)
    return eval_run
