"""Sentence-aligned chunking with a token budget and sentence overlap."""

from __future__ import annotations

from collections.abc import Callable

from .models import Chunk, Document


def build_chunks(doc: Document, count_tokens: Callable[[str], int], max_tokens: int,
                 overlap_sentences: int = 1) -> list[Chunk]:
    """Greedy packing of consecutive non-boilerplate sentences.

    Chunks never split a sentence, so each chunk maps back to exact sentences
    and therefore to exact pages / timestamps. Consecutive chunks share
    ``overlap_sentences`` sentences so a copied passage that straddles a chunk
    boundary is still seen whole by at least one chunk.
    """
    sents = [s for s in doc.sentences if not s.boilerplate]
    tokens = [count_tokens(s.text) for s in sents]
    chunks: list[Chunk] = []
    i = 0
    while i < len(sents):
        j, budget = i, 0
        while j < len(sents) and (j == i or budget + tokens[j] <= max_tokens):
            budget += tokens[j]
            j += 1
        members = sents[i:j]
        chunks.append(Chunk(doc_id=doc.doc_id, idx=len(chunks),
                            sentence_ids=[s.idx for s in members],
                            text=" ".join(s.text for s in members)))
        if j >= len(sents):
            break
        i = max(j - overlap_sentences, i + 1)
    return chunks
