import math
import re
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag import embedder as embedder_module
from app.rag import vector_store as vector_store_module
from app.rag.vector_store import VectorStore

DIMENSIONS = 8192


class FakeEmbedder:
    """Determinisztikus szózsák-embedding: modell letöltése nélkül is tesztelhető a keresés."""

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for token in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(token.encode("utf-8")) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture(autouse=True)
def isolated_ai(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Minden teszt hamis embeddert és saját, ideiglenes ChromaDB-t kap."""
    store = VectorStore(tmp_path / "chroma", "test_chunks")
    fake = FakeEmbedder()
    monkeypatch.setattr(embedder_module, "get_embedder", lambda: fake)
    monkeypatch.setattr(vector_store_module, "get_vector_store", lambda: store)


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)
