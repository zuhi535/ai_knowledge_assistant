import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Document
from app.db.session import get_db
from app.rag.llm import LLMError
from app.schemas.qa import AskRequest, AskResponse, SourceOut, SummaryResponse
from app.services.qa import answer_question
from app.services.summary import DocumentNotReadyError, summarize_document

router = APIRouter(tags=["qa"])

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest, db: DbSession, settings: AppSettings) -> AskResponse:
    """Kérdés a feltöltött dokumentumokról, forrásmegjelöléssel."""
    try:
        answer = answer_question(
            db,
            settings,
            request.question,
            request.document_ids,
            request.top_k,
            request.min_score,
        )
    except LLMError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return AskResponse(
        answer=answer.text,
        answered=answer.answered,
        sources=[
            SourceOut(
                ref=source.ref,
                chunk_id=source.chunk.chunk_id,
                document_id=source.chunk.document_id,
                filename=source.chunk.filename,
                page_number=source.chunk.page_number,
                text=source.chunk.text,
                score=source.chunk.score,
            )
            for source in answer.sources
        ],
    )


@router.post("/documents/{document_id}/summary", response_model=SummaryResponse)
def summarize(document_id: uuid.UUID, db: DbSession, settings: AppSettings) -> SummaryResponse:
    """Map-reduce összefoglaló a dokumentumról (CPU-n akár percekig is tarthat)."""
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "A dokumentum nem található.")
    try:
        result = summarize_document(db, settings, document)
    except DocumentNotReadyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return SummaryResponse(
        document_id=document.id,
        summary=result.summary,
        sections=result.sections,
        truncated=result.truncated,
    )
