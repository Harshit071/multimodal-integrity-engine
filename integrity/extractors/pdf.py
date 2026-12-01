"""PDF text extraction with running header/footer removal (PyMuPDF)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from ..models import Block, Status
from .errors import ExtractionError

MARGIN_FRACTION = 0.09  # top/bottom band of the page treated as header/footer zone
_PAGE_NUM = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)


def _key(text: str) -> str:
    """Normalise a margin line so 'Page 2 of 3' and 'Page 3 of 3' compare equal."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.strip().lower()))


def extract_pdf(path: Path) -> tuple[list[Block], dict]:
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(Status.CORRUPTED, f"Cannot open PDF: {exc}") from exc
    if doc.needs_pass:
        raise ExtractionError(Status.CORRUPTED, "PDF is password protected")

    with doc:
        pages = []
        for page in doc:
            height = page.rect.height
            blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0]
            pages.append([(b[1] / height, b[3] / height, b[4]) for b in blocks])

    # A margin line is a running header/footer if it repeats on at least half
    # of the pages (and on 2+ pages), or if it is just a page number.
    n_pages = len(pages)
    margin_counts: Counter[str] = Counter()
    for blocks in pages:
        keys = {_key(t) for y0, y1, t in blocks
                if y1 < MARGIN_FRACTION or y0 > 1 - MARGIN_FRACTION}
        margin_counts.update(keys)
    repeat_min = max(2, (n_pages + 1) // 2)
    running = {k for k, c in margin_counts.items() if c >= repeat_min}

    out: list[Block] = []
    stripped = 0
    para = 0
    for page_no, blocks in enumerate(pages, start=1):
        for y0, y1, text in blocks:
            in_margin = y1 < MARGIN_FRACTION or y0 > 1 - MARGIN_FRACTION
            key = _key(text)
            if in_margin and (key in running or _PAGE_NUM.match(text.strip())):
                stripped += 1
                continue
            if text.strip():
                para += 1
                out.append(Block(text=text, page=page_no, paragraph=para))

    meta = {"pages": n_pages, "header_footer_blocks_removed": stripped}
    if not out:
        meta["empty_reason"] = ("PDF has no text layer (scanned image?). "
                                "OCR is not enabled in this prototype.")
    return out, meta
