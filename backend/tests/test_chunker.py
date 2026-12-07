import pytest

from app.rag.chunker import chunk_pages, chunk_text
from app.rag.parsers import ParsedPage

SENTENCE = "A projekt célja egy dokumentumkérdező rendszer. "


def test_short_text_is_single_chunk() -> None:
    assert chunk_text("Rövid szöveg.", size=900, overlap=150) == ["Rövid szöveg."]


def test_chunks_respect_size_limit() -> None:
    chunks = chunk_text(SENTENCE * 80, size=900, overlap=150)

    assert len(chunks) > 1
    assert all(len(chunk) <= 900 for chunk in chunks)


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_text(SENTENCE * 80, size=900, overlap=150)

    assert chunks[0][-20:] in chunks[1]


def test_text_without_separators_is_hard_split() -> None:
    chunks = chunk_text("x" * 2500, size=1000, overlap=100)

    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert len(chunks) >= 3


def test_pages_keep_page_numbers_and_global_index() -> None:
    pages = [
        ParsedPage(1, SENTENCE * 40),
        ParsedPage(2, ""),
        ParsedPage(3, "Harmadik oldal szövege."),
    ]

    chunks = chunk_pages(pages, size=900, overlap=150)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.page_number for c in chunks} == {1, 3}
    assert chunks[-1].page_number == 3


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("valami", size=100, overlap=100)
