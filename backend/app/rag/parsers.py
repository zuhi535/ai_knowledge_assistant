import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document as load_docx
from docx.table import Table
from docx.text.paragraph import Paragraph

MIN_TEXT_CHARS = 20


class DocumentParsingError(Exception):
    """A dokumentum nem dolgozható fel. Az üzenet közvetlenül a felhasználónak szól."""


@dataclass(frozen=True)
class ParsedPage:
    """Egy oldalnyi szöveg. DOCX és TXT esetén nincs megbízható oldalszám (None)."""

    page_number: int | None
    text: str


def clean_text(text: str) -> str:
    """Egységesíti a sortöréseket és a szóközöket, eltávolítja a vezérlőkaraktereket."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(path: Path) -> list[ParsedPage]:
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise DocumentParsingError("A PDF fájl sérült vagy nem olvasható.") from exc
    with doc:
        if doc.needs_pass:
            raise DocumentParsingError("A PDF jelszóval védett, ezt nem tudjuk feldolgozni.")
        return [
            ParsedPage(number, clean_text(page.get_text("text")))
            for number, page in enumerate(doc, start=1)
        ]


def _parse_docx(path: Path) -> list[ParsedPage]:
    try:
        document = load_docx(str(path))
    except Exception as exc:
        raise DocumentParsingError("A DOCX fájl sérült vagy nem olvasható.") from exc

    blocks: list[str] = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            blocks.append(block.text)
        elif isinstance(block, Table):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows]
            blocks.append("\n".join(rows))
    return [ParsedPage(None, clean_text("\n\n".join(blocks)))]


def _parse_txt(path: Path) -> list[ParsedPage]:
    raw = path.read_bytes()
    # Sorrend: UTF-8 (BOM-mal is), majd a magyar Windows-os kódolás, végül latin-1.
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("latin-1")
    return [ParsedPage(None, clean_text(text))]


_PARSERS: dict[str, Callable[[Path], list[ParsedPage]]] = {
    "pdf": _parse_pdf,
    "docx": _parse_docx,
    "txt": _parse_txt,
}


def parse_document(path: Path, file_type: str) -> list[ParsedPage]:
    """Kinyeri a szöveget oldalanként. Kivételt dob, ha nincs feldolgozható szöveg."""
    parser = _PARSERS.get(file_type)
    if parser is None:
        raise DocumentParsingError(f"Nem támogatott fájltípus: {file_type}")

    pages = parser(path)
    if sum(len(page.text) for page in pages) < MIN_TEXT_CHARS:
        if file_type == "pdf":
            raise DocumentParsingError(
                "Nem található kinyerhető szöveg. A PDF valószínűleg szkennelt, "
                "képalapú dokumentum (OCR nélkül nem feldolgozható)."
            )
        raise DocumentParsingError("A dokumentum nem tartalmaz feldolgozható szöveget.")
    return pages
