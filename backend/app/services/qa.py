import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.rag import llm
from app.rag.prompt import NO_ANSWER_TEXT, ContextPassage, build_messages, extract_citations
from app.services.retrieval import RetrievedChunk, retrieve


@dataclass(frozen=True)
class Source:
    ref: int  # a válaszban szereplő [n] hivatkozás száma
    chunk: RetrievedChunk


@dataclass(frozen=True)
class Answer:
    text: str
    answered: bool
    sources: list[Source]


def _no_answer() -> Answer:
    return Answer(text=NO_ANSWER_TEXT, answered=False, sources=[])


def answer_question(
    db: Session,
    settings: Settings,
    question: str,
    document_ids: list[uuid.UUID] | None,
    top_k: int | None,
    min_score: float | None,
) -> Answer:
    """RAG: keresés -> (küszöb) -> prompt -> LLM -> forrásmegjelölés."""
    chunks = retrieve(
        db,
        question,
        document_ids,
        top_k or settings.retrieval_top_k,
        min_score if min_score is not None else settings.min_relevance_score,
    )
    if not chunks:
        return _no_answer()  # nincs elég releváns találat: az LLM-et meg sem hívjuk

    passages = [ContextPassage(c.filename, c.page_number, c.text) for c in chunks]
    text = llm.get_llm_client().chat(build_messages(question, passages))

    if not text or NO_ANSWER_TEXT in text:
        return _no_answer()

    # Csak a ténylegesen hivatkozott forrásokat adjuk vissza. Ha a modell nem hivatkozott
    # semmire, az összes felhasznált részletet megmutatjuk.
    refs = extract_citations(text, len(chunks)) or list(range(1, len(chunks) + 1))
    return Answer(text=text, answered=True, sources=[Source(r, chunks[r - 1]) for r in refs])
