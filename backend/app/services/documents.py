import logging
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Document, DocumentStatus
from app.rag import vector_store

logger = logging.getLogger(__name__)

ALLOWED_TYPES = frozenset({"pdf", "docx", "txt"})


class UnsupportedFileTypeError(ValueError):
    pass


class FileTooLargeError(ValueError):
    pass


class EmptyFileError(ValueError):
    pass


def stored_path(settings: Settings, document: Document) -> Path:
    """A lemezen UUID a fájlnév, így nincs ütközés és útvonal-manipuláció."""
    return settings.upload_dir / f"{document.id}.{document.file_type}"


def create_document(db: Session, settings: Settings, filename: str, data: bytes) -> Document:
    """Validálja és elmenti a fájlt, majd létrehozza a `processing` állapotú rekordot."""
    # Egyes böngészők/kliensek Windows-os teljes útvonalat küldenek.
    safe_name = Path(filename.replace("\\", "/")).name
    file_type = Path(safe_name).suffix.lower().lstrip(".")

    if file_type not in ALLOWED_TYPES:
        raise UnsupportedFileTypeError("Csak PDF, DOCX és TXT fájl tölthető fel.")
    if not data:
        raise EmptyFileError("A feltöltött fájl üres.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise FileTooLargeError(f"A fájl legfeljebb {settings.max_upload_mb} MB lehet.")

    document = Document(
        id=uuid.uuid4(),
        filename=safe_name[:255],
        file_type=file_type,
        size_bytes=len(data),
        status=DocumentStatus.PROCESSING,
    )
    path = stored_path(settings, document)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    try:
        db.add(document)
        db.commit()
    except Exception:
        db.rollback()
        path.unlink(missing_ok=True)
        raise
    return document


def delete_document(db: Session, settings: Settings, document: Document) -> None:
    path = stored_path(settings, document)
    document_id = document.id
    db.delete(document)  # a chunkok az ondelete="CASCADE" miatt törlődnek
    db.commit()
    path.unlink(missing_ok=True)
    try:
        vector_store.get_vector_store().delete_document(str(document_id))
    except Exception:
        # Az index újraépíthető a Postgresből, ezért a törlést nem buktatjuk el miatta.
        logger.warning("A vektorok törlése nem sikerült: %s", document_id, exc_info=True)
