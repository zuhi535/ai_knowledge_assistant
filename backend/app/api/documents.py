import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Chunk, Document
from app.db.session import get_db
from app.schemas.document import ChunkOut, DocumentOut
from app.services.documents import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    create_document,
    delete_document,
)
from app.services.ingestion import process_document

router = APIRouter(prefix="/documents", tags=["documents"])

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


def _get_document_or_404(db: Session, document_id: uuid.UUID) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "A dokumentum nem található.")
    return document


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    db: DbSession,
    settings: AppSettings,
) -> Document:
    """Feltölt egy dokumentumot. A feldolgozás háttérben fut, az állapotot a GET végpont mutatja."""
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)  # a limit felett nem olvasunk tovább
    try:
        document = create_document(db, settings, file.filename or "", data)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except FileTooLargeError as exc:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, str(exc)) from exc
    except EmptyFileError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    background_tasks.add_task(process_document, document.id)
    return document


@router.get("", response_model=list[DocumentOut])
def list_documents(db: DbSession) -> list[Document]:
    return list(db.scalars(select(Document).order_by(Document.created_at.desc())))


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, db: DbSession) -> Document:
    return _get_document_or_404(db, document_id)


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
def list_chunks(
    document_id: uuid.UUID, db: DbSession, limit: int = 20, offset: int = 0
) -> list[Chunk]:
    """A dokumentum szövegdarabjai (ellenőrzéshez és hibakereséshez)."""
    _get_document_or_404(db, document_id)
    query = (
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index)
        .limit(min(limit, 200))
        .offset(offset)
    )
    return list(db.scalars(query))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(document_id: uuid.UUID, db: DbSession, settings: AppSettings) -> None:
    delete_document(db, settings, _get_document_or_404(db, document_id))
