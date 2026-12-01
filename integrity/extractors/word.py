"""DOCX extraction. Body paragraphs and tables in reading order.

Section headers/footers are deliberately ignored. DOCX files carry no fixed
pagination, so pages come from explicit or last-rendered page breaks when
present, otherwise from a words-per-page estimate (flagged as estimated).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from docx import Document as load_docx
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn

from ..models import Block, Status
from .errors import ExtractionError

WORDS_PER_PAGE = 450


def _iter_body_text(document):
    """Yield (text, page_breaks_before) for paragraphs and table cells in order."""
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            breaks = len(child.findall(".//" + qn("w:lastRenderedPageBreak")))
            breaks += sum(1 for br in child.findall(".//" + qn("w:br"))
                          if br.get(qn("w:type")) == "page")
            text = "".join(t.text or "" for t in child.iter(qn("w:t")))
            yield text, breaks
        elif child.tag == qn("w:tbl"):
            for row in child.iter(qn("w:tr")):
                cells = ["".join(t.text or "" for t in cell.iter(qn("w:t")))
                         for cell in row.iter(qn("w:tc"))]
                yield " | ".join(c for c in cells if c.strip()), 0


def extract_docx(path: Path) -> tuple[list[Block], dict]:
    if not zipfile.is_zipfile(path):
        raise ExtractionError(Status.CORRUPTED, "Not a valid DOCX (ZIP container is broken)")
    try:
        document = load_docx(str(path))
    except (PackageNotFoundError, KeyError, zipfile.BadZipFile) as exc:
        raise ExtractionError(Status.CORRUPTED, f"Cannot parse DOCX: {exc}") from exc

    items = list(_iter_body_text(document))
    has_breaks = any(b for _, b in items)
    blocks: list[Block] = []
    page, words_so_far, para = 1, 0, 0
    for text, breaks in items:
        if has_breaks:
            page += breaks
        if not text.strip():
            continue
        para += 1
        if not has_breaks:
            page = 1 + words_so_far // WORDS_PER_PAGE
        words_so_far += len(text.split())
        blocks.append(Block(text=text, page=page, paragraph=para))

    return blocks, {"pages": page, "page_estimated": not has_breaks}
