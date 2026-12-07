from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.search import SearchHit, SearchRequest, SearchResponse
from app.services.retrieval import retrieve

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
def search_documents(
    request: SearchRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SearchResponse:
    """Szemantikus keresés a feltöltött dokumentumokban (a RAG-lánc első fele)."""
    min_score = request.min_score if request.min_score is not None else settings.min_relevance_score
    results = retrieve(db, request.query, request.document_ids, request.top_k, min_score)
    return SearchResponse(
        query=request.query,
        min_score=min_score,
        hits=[SearchHit.model_validate(result) for result in results],
    )
