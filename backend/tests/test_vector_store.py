from pathlib import Path

import pytest

from app.rag.vector_store import VectorStore


def _store(tmp_path: Path) -> VectorStore:
    store = VectorStore(tmp_path / "chroma", "unit_test")
    store.add(
        ids=["a", "b"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[{"document_id": "d1"}, {"document_id": "d2"}],
    )
    return store


def test_query_returns_nearest_first_with_cosine_score(tmp_path: Path) -> None:
    hits = _store(tmp_path).query([1.0, 0.0], top_k=2)

    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert hits[1].score == pytest.approx(0.0, abs=1e-3)


def test_document_filter_and_delete(tmp_path: Path) -> None:
    store = _store(tmp_path)

    assert [hit.chunk_id for hit in store.query([1.0, 0.0], 2, document_ids=["d2"])] == ["b"]

    store.delete_document("d1")
    assert store.count() == 1


def test_query_on_empty_store_returns_nothing(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma", "empty")

    assert store.query([1.0, 0.0], top_k=3) == []
