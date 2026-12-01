"""Retrieve-then-verify similarity matching.

1. Retrieve: every query chunk searches the chunk index (FAISS) for its top-k
   neighbours, with the query's own document excluded.
2. Verify: for each candidate chunk pair above ``chunk_candidate_threshold``,
   align the sentences inside the two chunks. A query sentence is flagged when
   either (a) its best source sentence reaches ``sentence_match_threshold``
   (verbatim copy or close paraphrase of one sentence), or (b) the chunk pair
   itself reaches ``chunk_match_threshold`` and the sentence still has
   ``sentence_support_threshold`` similarity to some sentence in the source
   chunk. Rule (b) catches restructured paraphrases, where meaning is shared at
   passage level but no single sentence pair scores highly.
3. Explain: flagged sentences are grouped into contiguous passages per source
   document and reported with locations and lexical overlap metrics.

Coverage (the reported percentage) is the share of the query's scorable words
that sit in flagged sentences. Boilerplate and very short sentences are not
scorable.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass

import numpy as np

from .config import Config
from .index import VectorIndex
from .models import Document, Sentence
from .normalize import word_set


@dataclass
class Evidence:
    query_sid: int
    source_doc: str
    source_sid: int
    score: float  # cosine of the query sentence and its best source sentence
    chunk_score: float  # cosine of the chunk pair the evidence was found in
    basis: str = "sentence"  # "sentence": strong alone; "passage": chunk pair matched


@dataclass
class Passage:
    source_doc: str
    query_sentences: list[Sentence]
    source_sentences: list[Sentence]
    evidence: list[Evidence]
    passage_score: float | None = None  # cosine of the two joined passages

    @property
    def score(self) -> float:
        """Reported similarity: passage-level cosine when computed, otherwise the
        mean sentence cosine."""
        if self.passage_score is not None:
            return self.passage_score
        return float(np.mean([e.score for e in self.evidence]))

    @property
    def chunk_score(self) -> float:
        return float(max(e.chunk_score for e in self.evidence))


def scorable(doc: Document, cfg: Config) -> list[Sentence]:
    return [s for s in doc.sentences
            if not s.boilerplate and s.n_words >= cfg.min_sentence_words]


def build_chunk_index(docs: list[Document], chunk_emb: dict[str, np.ndarray],
                      cfg: Config) -> VectorIndex:
    dim = next(iter(chunk_emb.values())).shape[1]
    index = VectorIndex(dim, cfg.index_type)
    for d in docs:
        if d.chunks:
            index.add(chunk_emb[d.doc_id], [d.doc_id] * len(d.chunks),
                      [(d.doc_id, c.idx) for c in d.chunks])
    return index


def find_evidence(query: Document, q_chunk_emb: np.ndarray, q_sent_emb: np.ndarray,
                  index: VectorIndex, corpus: dict[str, Document],
                  src_sent_emb: dict[str, np.ndarray], cfg: Config,
                  exclude_self: bool = True) -> dict[tuple[int, str], Evidence]:
    """Best evidence for each (query sentence, source document) pair."""
    if not query.chunks or len(index) == 0:
        return {}
    allowed = {s.idx for s in scorable(query, cfg)}
    hits = index.search(q_chunk_emb, cfg.retrieval_top_k,
                        exclude_owner=query.doc_id if exclude_self else None)
    q_sent = q_sent_emb
    best: dict[tuple[int, str], Evidence] = {}

    for q_chunk, row in zip(query.chunks, hits):
        q_ids = [i for i in q_chunk.sentence_ids if i in allowed]
        if not q_ids:
            continue
        for row_id, chunk_score in row:
            if chunk_score < cfg.chunk_candidate_threshold:
                continue
            src_doc_id, src_chunk_idx = index.payload[row_id]
            if exclude_self and src_doc_id == query.doc_id:  # defensive; index already excludes
                continue
            src_doc = corpus[src_doc_id]
            s_ids = [i for i in src_doc.chunks[src_chunk_idx].sentence_ids
                     if src_doc.sentences[i].n_words >= cfg.min_sentence_words]
            if not s_ids:
                continue
            sims = q_sent[q_ids] @ src_sent_emb[src_doc_id][s_ids].T
            passage_hit = chunk_score >= cfg.chunk_match_threshold
            for qi, q_sid in enumerate(q_ids):
                j = int(np.argmax(sims[qi]))
                score = float(sims[qi, j])
                if score >= cfg.sentence_match_threshold:
                    basis = "sentence"
                elif passage_hit and score >= cfg.sentence_support_threshold:
                    basis = "passage"
                else:
                    continue
                key = (q_sid, src_doc_id)
                if key not in best or (score, chunk_score) > (best[key].score,
                                                               best[key].chunk_score):
                    best[key] = Evidence(q_sid, src_doc_id, s_ids[j], score, chunk_score,
                                         basis)
    return best


def coverage(query: Document, evidence: dict[tuple[int, str], Evidence], cfg: Config,
             source: str | None = None) -> float:
    """Percent of scorable words flagged (optionally against one source only)."""
    sents = scorable(query, cfg)
    total = sum(s.n_words for s in sents)
    if total == 0:
        return 0.0
    flagged = {sid for (sid, src) in evidence if source is None or src == source}
    hit = sum(s.n_words for s in sents if s.idx in flagged)
    return round(100.0 * hit / total, 1)


def build_passages(query: Document, evidence: dict[tuple[int, str], Evidence],
                   corpus: dict[str, Document]) -> list[Passage]:
    """Group flagged sentences into contiguous passages per source document."""
    by_source: dict[str, list[Evidence]] = {}
    for ev in evidence.values():
        by_source.setdefault(ev.source_doc, []).append(ev)

    passages: list[Passage] = []
    for src, evs in by_source.items():
        evs.sort(key=lambda e: e.query_sid)
        group: list[Evidence] = [evs[0]]
        for ev in evs[1:]:
            if ev.query_sid - group[-1].query_sid <= 2:  # allow one skipped sentence
                group.append(ev)
            else:
                passages.append(_passage(query, corpus[src], group))
                group = [ev]
        passages.append(_passage(query, corpus[src], group))
    return passages


def score_passages(passages: list[Passage], encode) -> None:
    """Embed each joined query/source passage pair and store their cosine."""
    if not passages:
        return
    q = encode([" ".join(s.text for s in p.query_sentences) for p in passages])
    s = encode([" ".join(s.text for s in p.source_sentences) for p in passages])
    for p, a, b in zip(passages, q, s):
        p.passage_score = float(np.dot(a, b))
    passages.sort(key=lambda p: (-p.score, p.source_doc))


def _passage(query: Document, src: Document, group: list[Evidence]) -> Passage:
    q = [query.sentences[e.query_sid] for e in group]
    s_ids = sorted({e.source_sid for e in group})
    return Passage(source_doc=src.doc_id, query_sentences=q,
                   source_sentences=[src.sentences[i] for i in s_ids], evidence=group)


def lexical_metrics(a: str, b: str) -> dict[str, float]:
    """Jaccard on word sets and a Levenshtein-style character ratio."""
    wa, wb = word_set(a), word_set(b)
    jaccard = len(wa & wb) / len(wa | wb) if wa | wb else 0.0
    ratio = difflib.SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()
    return {"jaccard": round(jaccard, 3), "char_ratio": round(ratio, 3)}


def match_type(jaccard: float, cfg: Config) -> str:
    if jaccard >= cfg.verbatim_jaccard:
        return "verbatim"
    if jaccard >= cfg.near_verbatim_jaccard:
        return "near_verbatim"
    return "paraphrase"
