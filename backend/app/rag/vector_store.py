from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings

ADD_BATCH_SIZE = 500


@dataclass(frozen=True)
class VectorHit:
    chunk_id: str
    score: float  # koszinusz-hasonlóság: 1.0 = azonos irány


class VectorStore:
    """Vékony réteg a ChromaDB fölött. Csak keresési index, az igazságforrás a Postgres."""

    def __init__(self, path: Path, collection_name: str) -> None:
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for start in range(0, len(ids), ADD_BATCH_SIZE):
            end = start + ADD_BATCH_SIZE
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()

    def query(
        self,
        embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[VectorHit]:
        if self.count() == 0:
            return []
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        result = self._collection.query(query_embeddings=[embedding], n_results=top_k, where=where)
        ids = (result["ids"] or [[]])[0]
        distances = (result["distances"] or [[]])[0]
        # A Chroma koszinusz-távolságot ad: hasonlóság = 1 - távolság.
        return [
            VectorHit(chunk_id, 1.0 - distance)
            for chunk_id, distance in zip(ids, distances, strict=True)
        ]


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(settings.chroma_dir, settings.chroma_collection)
