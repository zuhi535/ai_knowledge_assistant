from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Chunk, Document, DocumentStatus
from app.rag import llm
from app.rag.prompt import (
    combine_summary_messages,
    section_summary_messages,
    single_summary_messages,
)

SEPARATOR = "\n\n"


class DocumentNotReadyError(Exception):
    pass


@dataclass(frozen=True)
class SummaryResult:
    summary: str
    sections: int
    truncated: bool


def group_sections(texts: list[str], max_chars: int) -> list[str]:
    """A chunkokat egymás után szakaszokba fűzi, szakaszonként legfeljebb max_chars karakter."""
    sections: list[str] = []
    current: list[str] = []
    length = 0
    for text in texts:
        added = len(text) + (len(SEPARATOR) if current else 0)
        if current and length + added > max_chars:
            sections.append(SEPARATOR.join(current))
            current, length, added = [], 0, len(text)
        current.append(text)
        length += added
    if current:
        sections.append(SEPARATOR.join(current))
    return sections


def sample_sections(sections: list[str], limit: int) -> list[str]:
    """Egyenletesen mintavételez (az első és az utolsó szakasz mindig benne van)."""
    limit = max(limit, 2)
    if len(sections) <= limit:
        return sections
    last = len(sections) - 1
    indices = sorted({round(i * last / (limit - 1)) for i in range(limit)})
    return [sections[i] for i in indices]


def summarize_document(db: Session, settings: Settings, document: Document) -> SummaryResult:
    if document.status != DocumentStatus.READY:
        raise DocumentNotReadyError("A dokumentum feldolgozása még nem fejeződött be.")

    texts = list(
        db.scalars(
            select(Chunk.text).where(Chunk.document_id == document.id).order_by(Chunk.chunk_index)
        )
    )
    sections = group_sections(texts, settings.summary_section_chars)
    truncated = len(sections) > settings.summary_max_sections
    if truncated:
        sections = sample_sections(sections, settings.summary_max_sections)

    client = llm.get_llm_client()
    if len(sections) == 1:
        summary = client.chat(single_summary_messages(sections[0]))
    else:
        partials = [client.chat(section_summary_messages(section)) for section in sections]
        summary = client.chat(combine_summary_messages(SEPARATOR.join(partials)))

    return SummaryResult(summary=summary, sections=len(sections), truncated=truncated)
