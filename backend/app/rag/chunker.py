from dataclasses import dataclass

from app.rag.parsers import ParsedPage

# Egyre finomabb határok: bekezdés, sor, mondat, szó.
SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class TextChunk:
    index: int
    page_number: int | None
    text: str


def _split(text: str, separators: tuple[str, ...], size: int) -> list[str]:
    """Rekurzívan addig bontja a szöveget, amíg minden darab belefér a méretkorlátba."""
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i : i + size] for i in range(0, len(text), size)]

    separator, rest = separators[0], separators[1:]
    parts = text.split(separator)
    # A határoló a darab végén marad, így összefűzéskor nem vész el.
    pieces = [part + separator for part in parts[:-1]] + [parts[-1]]

    result: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        result.extend(_split(piece, rest, size) if len(piece) > size else [piece])
    return result


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Összefűzi a kis darabokat chunkokká, a chunkok végét átfedésként átviszi a következőbe."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in pieces:
        if current and current_len + len(piece) > size:
            chunks.append("".join(current).strip())
            while current and (current_len > overlap or current_len + len(piece) > size):
                current_len -= len(current.pop(0))
        current.append(piece)
        current_len += len(piece)

    if current:
        chunks.append("".join(current).strip())
    return [chunk for chunk in chunks if chunk]


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Érvénytelen chunk-beállítás: 0 <= overlap < size szükséges.")
    return _merge(_split(text, SEPARATORS, size), size, overlap)


def chunk_pages(pages: list[ParsedPage], size: int = 900, overlap: int = 150) -> list[TextChunk]:
    """Oldalanként darabol, így minden chunk pontos oldalszámot kap."""
    chunks: list[TextChunk] = []
    for page in pages:
        for text in chunk_text(page.text, size, overlap):
            chunks.append(TextChunk(index=len(chunks), page_number=page.page_number, text=text))
    return chunks
