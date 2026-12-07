import uuid

from pydantic import BaseModel, ConfigDict, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    # Üres vagy hiányzó lista: az összes dokumentumban keres.
    document_ids: list[uuid.UUID] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    # Ha nincs megadva, a szerver alapértelmezett küszöbe érvényes. 0: minden találat.
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class SearchHit(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    chunk_index: int
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    min_score: float
    hits: list[SearchHit]
