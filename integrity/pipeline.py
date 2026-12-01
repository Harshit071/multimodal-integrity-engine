"""End-to-end orchestration: ingest, embed, de-template, chunk, index, match, score."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import matching
from .ai_detect import AIResult, estimate_ai_likelihood, get_scorer
from .boilerplate import mark_boilerplate
from .chunking import build_chunks
from .config import Config
from .embeddings import Embedder, SentenceTransformerEmbedder
from .extractors import extract_document
from .index import VectorIndex
from .models import Block, Document
from .normalize import blocks_to_sentences, clean_text
from .scoring import explain, risk_level

log = logging.getLogger(__name__)

IGNORED_FILES = {"dataset_manifest.json", ".ds_store", "thumbs.db"}


@dataclass
class Collection:
    """A set of documents with their sentence and chunk embeddings."""

    docs: dict[str, Document] = field(default_factory=dict)
    sent_emb: dict[str, np.ndarray] = field(default_factory=dict)
    chunk_emb: dict[str, np.ndarray] = field(default_factory=dict)
    index: VectorIndex | None = None

    @property
    def ok_docs(self) -> list[Document]:
        return [d for d in self.docs.values() if d.ok]


@dataclass
class DocResult:
    doc: Document
    risk: str = "NOT_EVALUATED"
    peer_pct: float = 0.0
    external_pct: float = 0.0
    ai: AIResult | None = None
    peer_passages: list[matching.Passage] = field(default_factory=list)
    external_passages: list[matching.Passage] = field(default_factory=list)
    pair_overlap: dict[str, float] = field(default_factory=dict)
    external_overlap: dict[str, float] = field(default_factory=dict)
    boilerplate_sentences: int = 0
    boilerplate_words: int = 0
    explanation: str = ""


def discover(input_dir: Path, recursive: bool = True) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    files = [p for p in sorted(input_dir.glob(pattern))
             if p.is_file() and not p.name.startswith(".")
             and p.name.lower() not in IGNORED_FILES]
    return files


class IntegrityPipeline:
    def __init__(self, cfg: Config, embedder: Embedder | None = None, enable_ai: bool = True):
        self.cfg = cfg
        self.embedder = embedder or SentenceTransformerEmbedder(cfg.embedding_model, cfg.device)
        self.ai_scorer = get_scorer(cfg.ai_lm_model, cfg.device) if enable_ai else None

    # ------------------------------------------------------------------ ingest
    def load(self, paths: list[Path], root: Path) -> list[Document]:
        docs = []
        for path in paths:
            doc_id = path.relative_to(root).as_posix()
            docs.append(extract_document(path, self.cfg, doc_id))
        return docs

    def load_template(self, template_file: Path | None) -> np.ndarray | None:
        if template_file is None:
            return None
        text = clean_text(template_file.read_text(encoding="utf-8", errors="replace"))
        sents = blocks_to_sentences("template", [Block(text=text)])
        return self.embedder.encode([s.text for s in sents])

    # ------------------------------------------------------------------ index
    def build_collection(self, docs: list[Document], detect_boilerplate: bool,
                         template_emb: np.ndarray | None = None) -> Collection:
        col = Collection(docs={d.doc_id: d for d in docs})
        ok = col.ok_docs
        for d in ok:
            col.sent_emb[d.doc_id] = self.embedder.encode([s.text for s in d.sentences])
        if detect_boilerplate:
            mark_boilerplate(ok, col.sent_emb, self.cfg, template_emb)
        for d in ok:
            d.chunks = build_chunks(d, self.embedder.count_tokens, self.cfg.chunk_max_tokens,
                                    self.cfg.chunk_overlap_sentences)
            col.chunk_emb[d.doc_id] = self.embedder.encode([c.text for c in d.chunks])
        if ok:
            col.index = matching.build_chunk_index(ok, col.chunk_emb, self.cfg)
        return col

    # ------------------------------------------------------------------ analyse
    def analyze(self, subs: Collection, refs: Collection | None) -> list[DocResult]:
        cfg = self.cfg
        results = []
        for doc in subs.docs.values():
            res = DocResult(doc=doc)
            if not doc.ok:
                res.explanation = f"Not evaluated: {doc.message}."
                results.append(res)
                continue

            q_chunks, q_sents = subs.chunk_emb[doc.doc_id], subs.sent_emb[doc.doc_id]
            peer_ev = matching.find_evidence(doc, q_chunks, q_sents, subs.index, subs.docs,
                                             subs.sent_emb, cfg, exclude_self=True)
            res.peer_pct = matching.coverage(doc, peer_ev, cfg)
            res.peer_passages = matching.build_passages(doc, peer_ev, subs.docs)
            matching.score_passages(res.peer_passages, self.embedder.encode)
            res.pair_overlap = {src: matching.coverage(doc, peer_ev, cfg, src)
                                for src in {s for _, s in peer_ev}}

            if refs is not None and refs.index is not None:
                ext_ev = matching.find_evidence(doc, q_chunks, q_sents, refs.index, refs.docs,
                                                refs.sent_emb, cfg, exclude_self=False)
                res.external_pct = matching.coverage(doc, ext_ev, cfg)
                res.external_passages = matching.build_passages(doc, ext_ev, refs.docs)
                matching.score_passages(res.external_passages, self.embedder.encode)
                res.external_overlap = {src: matching.coverage(doc, ext_ev, cfg, src)
                                        for src in {s for _, s in ext_ev}}

            res.ai = estimate_ai_likelihood(doc, self.ai_scorer, cfg.ai_min_words)
            bp = [s for s in doc.sentences if s.boilerplate]
            res.boilerplate_sentences = len(bp)
            res.boilerplate_words = sum(s.n_words for s in bp)
            res.risk = risk_level(True, res.peer_pct, res.external_pct, res.ai.probability, cfg)
            res.explanation = explain(
                _source_summary(res.peer_passages, res.pair_overlap, cfg),
                _source_summary(res.external_passages, res.external_overlap, cfg),
                res.peer_pct, res.external_pct,
                {"probability": res.ai.probability, "confidence": res.ai.confidence,
                 "signals": res.ai.signals, "note": res.ai.note},
                res.boilerplate_words, res.risk, cfg)
            results.append(res)
            log.info("%s: risk=%s peer=%.1f%% external=%.1f%% ai=%.1f%%", doc.doc_id,
                     res.risk, res.peer_pct, res.external_pct, res.ai.probability)
        return results

    # ------------------------------------------------------------------ run
    def run(self, input_dir: Path, reference_dir: Path | None = None,
            template_file: Path | None = None
            ) -> tuple[list[DocResult], Collection, Collection | None]:
        paths = discover(input_dir)
        log.info("Found %d files in %s", len(paths), input_dir)
        subs = self.build_collection(self.load(paths, input_dir), detect_boilerplate=True,
                                     template_emb=self.load_template(template_file))
        refs = None
        if reference_dir is not None and reference_dir.is_dir():
            ref_docs = self.load(discover(reference_dir), reference_dir)
            refs = self.build_collection(ref_docs, detect_boilerplate=False)
            log.info("Reference corpus: %d documents", len(refs.ok_docs))
        return self.analyze(subs, refs), subs, refs


def _source_summary(passages: list[matching.Passage], overlap: dict[str, float],
                    cfg: Config) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in passages:
        info = out.setdefault(p.source_doc, {"pct": overlap.get(p.source_doc, 0.0), "n": 0,
                                             "types": set()})
        info["n"] += 1
        lex = matching.lexical_metrics(" ".join(s.text for s in p.query_sentences),
                                       " ".join(s.text for s in p.source_sentences))
        info["types"].add(matching.match_type(lex["jaccard"], cfg))
    return out
