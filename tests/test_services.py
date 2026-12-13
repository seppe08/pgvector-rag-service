import uuid
from types import SimpleNamespace

from app.services.evaluator import _percentile
from app.services.ingestion import chunk_text
from app.services.retrieval import reciprocal_rank_fusion


def test_chunk_text_sliding_window():
    text = "a" * 1200
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) == 3
    assert len(chunks[0]) == 500
    assert len(chunks[1]) == 500
    assert len(chunks[2]) == 400


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_reciprocal_rank_fusion_prioritizes_shared_chunks():
    c1 = SimpleNamespace(id=uuid.uuid4(), content="only vector")
    c2 = SimpleNamespace(id=uuid.uuid4(), content="in both lists")
    c3 = SimpleNamespace(id=uuid.uuid4(), content="only fts")

    # c2 appears at rank 2 in both lists -> higher combined RRF score than c1 or c3
    fused = reciprocal_rank_fusion([[c1, c2], [c3, c2]], k=60, top_k=3)
    assert fused[0][0].id == c2.id
    assert fused[0][1] > fused[1][1]


def test_percentile_p95():
    latencies = [10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0, 30.0, 40.0, 200.0]
    assert _percentile(latencies, 95) == 200.0
    assert _percentile([], 95) == 0.0
