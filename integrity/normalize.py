"""Text cleaning and sentence segmentation that keeps source locations."""

from __future__ import annotations

import re
import unicodedata

from .models import Block, Sentence

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", "−": "-", " ": " "})
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_WS = re.compile(r"\s+")

# Abbreviations that end with a period but do not end a sentence.
_ABBREV = {"e.g", "i.e", "etc", "vs", "dr", "mr", "mrs", "ms", "prof", "inc", "ltd", "co",
           "no", "fig", "approx", "st", "jr", "sr", "u.s", "u.k", "a.m", "p.m"}
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def clean_text(text: str) -> str:
    """Unicode-normalise, fix ligatures and quotes, join hyphenated line breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTES)
    text = _CONTROL.sub(" ", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    return _WS.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Rule-based splitter. Good enough for business prose and ASR output."""
    if not text:
        return []
    parts: list[str] = []
    start = 0
    for m in _SENT_END.finditer(text):
        candidate = text[start:m.start()].strip()
        last_word = candidate.rsplit(" ", 1)[-1].rstrip(".!?\"')]").lower()
        if last_word in _ABBREV or re.fullmatch(r"[a-z]", last_word or "x"):
            continue
        if candidate:
            parts.append(candidate)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def blocks_to_sentences(doc_id: str, blocks: list[Block]) -> list[Sentence]:
    """Clean every block, split it into sentences and carry locations over."""
    if blocks and all(b.start is not None and b.end is not None for b in blocks):
        return _timed_blocks_to_sentences(doc_id, blocks)
    sentences: list[Sentence] = []
    for block in blocks:
        for part in split_sentences(clean_text(block.text)):
            sentences.append(Sentence(doc_id=doc_id, idx=len(sentences), text=part,
                                      page=block.page, paragraph=block.paragraph))
    return sentences


def _timed_blocks_to_sentences(doc_id: str, blocks: list[Block]) -> list[Sentence]:
    """ASR segments often cut a sentence in two, so join the whole transcript,
    split it into sentences, then map each sentence back to time by character
    offset (linear interpolation inside the segment it falls in)."""
    pieces, spans, pos = [], [], 0
    for b in blocks:
        t = clean_text(b.text)
        if not t:
            continue
        pieces.append(t)
        spans.append((pos, pos + len(t), b.start, b.end))
        pos += len(t) + 1
    text = " ".join(pieces)

    def time_at(offset: int) -> float:
        for a, z, t0, t1 in spans:
            if offset <= z:
                frac = 0.0 if z == a else max(0, offset - a) / (z - a)
                return t0 + (t1 - t0) * frac
        return spans[-1][3]

    sentences, cursor = [], 0
    for part in split_sentences(text):
        p = text.find(part, cursor)
        p = cursor if p < 0 else p
        cursor = p + len(part)
        sentences.append(Sentence(doc_id=doc_id, idx=len(sentences), text=part,
                                  start=time_at(p), end=time_at(cursor)))
    return sentences


def word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))
