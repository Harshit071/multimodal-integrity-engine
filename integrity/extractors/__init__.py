"""Format-specific extractors. Each returns a list of located text Blocks.

Extractors raise ExtractionError for expected failures (empty, corrupted,
silent). ``extract_document`` converts any failure, expected or not, into a
Document with a non-OK status so one bad file never stops the batch.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..config import Config
from ..models import Block, Document, Modality, Status
from ..normalize import blocks_to_sentences
from .errors import ExtractionError

log = logging.getLogger(__name__)

PDF_EXT = {".pdf"}
DOCX_EXT = {".docx"}
TEXT_EXT = {".txt", ".md"}
MEDIA_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mp3", ".wav", ".m4a",
             ".flac", ".ogg"}
SUPPORTED_EXT = PDF_EXT | DOCX_EXT | TEXT_EXT | MEDIA_EXT


def modality_for(path: Path) -> Modality | None:
    ext = path.suffix.lower()
    if ext in PDF_EXT:
        return Modality.PDF
    if ext in DOCX_EXT:
        return Modality.DOCX
    if ext in TEXT_EXT:
        return Modality.TEXT
    if ext in MEDIA_EXT:
        return Modality.AUDIO
    return None


def _extract_blocks(path: Path, modality: Modality, cfg: Config) -> tuple[list[Block], dict]:
    # Imports are local so that, for example, a broken ASR install does not
    # prevent PDFs from being processed.
    if modality is Modality.PDF:
        from .pdf import extract_pdf
        return extract_pdf(path)
    if modality is Modality.DOCX:
        from .word import extract_docx
        return extract_docx(path)
    if modality is Modality.TEXT:
        from .text import extract_text
        return extract_text(path)
    from .media import extract_media
    return extract_media(path, cfg)


def extract_document(path: Path, cfg: Config, doc_id: str | None = None) -> Document:
    doc_id = doc_id or path.name
    modality = modality_for(path)
    doc = Document(doc_id=doc_id, path=str(path), modality=modality)

    if modality is None:
        doc.status, doc.message = Status.UNSUPPORTED, f"Unsupported extension '{path.suffix}'"
    elif path.stat().st_size == 0:
        doc.status, doc.message = Status.EMPTY_FILE, "File is 0 bytes"
    else:
        try:
            blocks, meta = _extract_blocks(path, modality, cfg)
            doc.meta.update(meta)
            doc.page_estimated = bool(meta.get("page_estimated", False))
            doc.sentences = blocks_to_sentences(doc_id, blocks)
            n_words = sum(s.n_words for s in doc.sentences)
            doc.meta["n_words"] = n_words
            if n_words == 0:
                doc.status = Status.NO_TEXT
                doc.message = meta.get("empty_reason", "No extractable text")
            elif n_words < cfg.min_document_words:
                doc.status = Status.INSUFFICIENT_TEXT
                doc.message = (f"Only {n_words} words extracted "
                               f"(minimum {cfg.min_document_words})")
        except ExtractionError as exc:
            doc.status, doc.message = exc.status, str(exc)
        except Exception as exc:  # noqa: BLE001  any parser crash becomes a flagged file
            doc.status = Status.CORRUPTED
            doc.message = f"{type(exc).__name__}: {exc}"

    if doc.ok:
        log.info("Extracted %s: %d sentences, %d words", doc_id, len(doc.sentences),
                 doc.meta.get("n_words", 0))
    else:
        log.warning("Skipping %s [%s]: %s", doc_id, doc.status.value, doc.message)
    return doc


__all__ = ["ExtractionError", "SUPPORTED_EXT", "extract_document", "modality_for"]
