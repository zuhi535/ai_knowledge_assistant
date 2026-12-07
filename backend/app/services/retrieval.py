import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.rag import embedder, vector_store


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    chunk_index: int
    text: str
    score: float


def retrieve(
    db: Session,
    query: str,
    document_ids: list[uuid.UUID] | None,
    top_k: int,
    min_score: float,
) -> list[RetrievedChunk]:
    """Szemantikus keresés: kérdés-embedding -> Chroma -> küszöb -> szövegek a Postgresből."""
    query_vector = embedder.get_embedder().embed_query(query)
    id_filter = [str(doc_id) for doc_id in document_ids] if document_ids else None
    hits = vector_store.get_vector_store().query(query_vector, top_k, id_filter)

    hits = [hit for hit in hits if hit.score >= min_score]
    if not hits:
        return []

    rows = db.execute(
        select(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.id.in_([uuid.UUID(hit.chunk_id) for hit in hits]))
    ).all()
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}

    results: list[RetrievedChunk] = []
    for hit in hits:
        entry = by_id.get(uuid.UUID(hit.chunk_id))
        if entry is None:  # árva vektor: az index előrébb jár a Postgresnél
            continue
        chunk, filename = entry
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=hit.score,
            )
        )
    return results
