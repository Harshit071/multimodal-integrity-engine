"""Shared template / boilerplate detection (Scenario 4).

A sentence is boilerplate when a near-identical sentence (cosine >=
``boilerplate_similarity``) appears in at least ``boilerplate_min_docs``
distinct submissions. Case prompts, question text, required citations and
institutional disclaimers behave this way; copying between two students does
not, because it involves only two documents.

Sentences that match an explicitly supplied template file are also marked.
"""

from __future__ import annotations

import logging

import numpy as np

from .config import Config
from .index import VectorIndex
from .models import Document

log = logging.getLogger(__name__)


def mark_boilerplate(docs: list[Document], sent_emb: dict[str, np.ndarray], cfg: Config,
                     template_emb: np.ndarray | None = None) -> int:
    """Set ``Sentence.boilerplate`` in place. Returns the number of sentences marked."""
    if not cfg.boilerplate_enabled:
        return 0
    docs = [d for d in docs if d.ok and len(d.sentences)]
    if not docs:
        return 0

    index = VectorIndex(next(iter(sent_emb.values())).shape[1], "flat")
    for d in docs:
        index.add(sent_emb[d.doc_id], [d.doc_id] * len(d.sentences),
                  [s.idx for s in d.sentences])

    k = min(len(index), max(64, cfg.boilerplate_min_docs * 8))
    marked = 0
    for d in docs:
        hits = index.search(sent_emb[d.doc_id], k)
        template_hit = None
        if template_emb is not None and len(template_emb):
            template_hit = (sent_emb[d.doc_id] @ template_emb.T).max(axis=1)
        thr = cfg.boilerplate_similarity
        for s, row in zip(d.sentences, hits):
            owners = {index.owners[i] for i, score in row if score >= thr}
            in_template = template_hit is not None and template_hit[s.idx] >= thr
            if len(owners) >= cfg.boilerplate_min_docs or in_template:
                s.boilerplate = True
                marked += 1
    log.info("Boilerplate detection marked %d sentences across %d documents", marked, len(docs))
    return marked
