from pathlib import Path

import pymupdf
import pytest
from docx import Document

from app.rag.parsers import DocumentParsingError, parse_document


def test_txt_utf8(tmp_path: Path) -> None:
    path = tmp_path / "minta.txt"
    path.write_text("Árvíztűrő tükörfúrógép, ez egy magyar tesztmondat.", encoding="utf-8")

    pages = parse_document(path, "txt")

    assert "Árvíztűrő" in pages[0].text
    assert pages[0].page_number is None


def test_txt_cp1250_fallback(tmp_path: Path) -> None:
    path = tmp_path / "regi.txt"
    path.write_bytes("Őszi szél fúj a tűzfalon át, ez egy teszt.".encode("cp1250"))

    pages = parse_document(path, "txt")

    assert "Őszi szél" in pages[0].text


def test_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "minta.docx"
    doc = Document()
    doc.add_paragraph("Első bekezdés a dokumentumban.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Név"
    table.rows[0].cells[1].text = "Érték"
    doc.save(str(path))

    pages = parse_document(path, "docx")

    assert "Első bekezdés" in pages[0].text
    assert "Név | Érték" in pages[0].text


def test_pdf_keeps_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "minta.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Content of the first page of the test.")
    pdf.new_page().insert_text((72, 72), "Content of the second page of the test.")
    pdf.save(str(path))
    pdf.close()

    pages = parse_document(path, "pdf")

    assert [p.page_number for p in pages] == [1, 2]
    assert "first page" in pages[0].text
    assert "second page" in pages[1].text


def test_scanned_pdf_without_text_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ures.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(str(path))
    pdf.close()

    with pytest.raises(DocumentParsingError, match="szkennelt"):
        parse_document(path, "pdf")
