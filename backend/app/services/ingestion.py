import logging
import uuid

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document, DocumentStatus
from app.db.session import SessionLocal
from app.rag import embedder, vector_store
from app.rag.chunker import chunk_pages
from app.rag.parsers import DocumentParsingError, parse_document
from app.services.documents import stored_path

logger = logging.getLogger(__name__)


def _mark_failed(db: Session, document_id: uuid.UUID, message: str) -> None:
    document = db.get(Document, document_id)
    if document is not None:
        document.status = DocumentStatus.FAILED
        document.error = message
        db.commit()


def _remove_vectors(document_id: uuid.UUID) -> None:
    """Hiba után takarít: a félig indexelt dokumentum vektorai ne maradjanak az indexben."""
    try:
        vector_store.get_vector_store().delete_document(str(document_id))
    except Exception:
        logger.warning("A vektorok törlése nem sikerült: %s", document_id, exc_info=True)


def process_document(document_id: uuid.UUID) -> None:
    """Háttérfeladat: parse -> chunk -> mentés -> embedding -> indexelés."""
    settings = get_settings()
    with SessionLocal() as db:
        document = db.get(Document, document_id)
        if document is None:
            logger.warning("A feldolgozandó dokumentum nem létezik: %s", document_id)
            return

        try:
            pages = parse_document(stored_path(settings, document), document.file_type)
            text_chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
            if not text_chunks:
                raise DocumentParsingError("A dokumentumból nem készíthető szövegdarab.")

            rows = [
                Chunk(
                    id=uuid.uuid4(),
                    document_id=document.id,
                    chunk_index=chunk.index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                )
                for chunk in text_chunks
            ]
            db.add_all(rows)
            db.flush()

            vectors = embedder.get_embedder().embed_passages([row.text for row in rows])
            vector_store.get_vector_store().add(
                ids=[str(row.id) for row in rows],
                embeddings=vectors,
                metadatas=[
                    {
                        "document_id": str(document.id),
                        "chunk_index": row.chunk_index,
                        # A Chroma nem fogad el None értéket a metaadatban.
                        **({"page_number": row.page_number} if row.page_number else {}),
                    }
                    for row in rows
                ],
            )

            document.page_count = len(pages) if document.file_type == "pdf" else None
            document.status = DocumentStatus.READY
            document.error = None
            db.commit()
            logger.info("Feldolgozva és indexelve: %s (%d chunk)", document.filename, len(rows))
        except DocumentParsingError as exc:
            db.rollback()
            _remove_vectors(document_id)
            _mark_failed(db, document_id, str(exc))
        except Exception:
            logger.exception("Váratlan hiba a dokumentum feldolgozásakor: %s", document_id)
            db.rollback()
            _remove_vectors(document_id)
            _mark_failed(db, document_id, "Váratlan hiba történt a feldolgozás közben.")
