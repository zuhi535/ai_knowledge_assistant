import uuid

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    # Üres vagy hiányzó lista: az összes dokumentumban keres.
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class SourceOut(BaseModel):
    ref: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    # False: a dokumentumok nem tartalmaznak elég információt (a források ilyenkor üresek).
    answered: bool
    sources: list[SourceOut]


class SummaryResponse(BaseModel):
    document_id: uuid.UUID
    summary: str
    sections: int
    # True: a dokumentum túl hosszú volt, az összefoglaló mintavételezett szakaszokból készült.
    truncated: bool
