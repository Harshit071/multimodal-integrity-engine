"""Pipeline configuration. Defaults live here; config.yaml can override any field."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    whisper_model: str = "base"
    whisper_compute_type: str = "int8"
    whisper_language: str | None = "en"
    ai_lm_model: str = "distilgpt2"
    device: str = "cpu"

    # Ingestion
    max_media_seconds: int = 600
    min_document_words: int = 15
    min_sentence_words: int = 5

    # Chunking (token counts use the embedding model's own tokenizer)
    chunk_max_tokens: int = 128
    chunk_overlap_sentences: int = 1

    # Vector index: "flat" (exact) or "hnsw" (approximate)
    index_type: str = "flat"
    retrieval_top_k: int = 8

    # Matching thresholds (cosine similarity on L2-normalised embeddings)
    chunk_candidate_threshold: float = 0.55   # retrieval floor, nothing flagged below
    chunk_match_threshold: float = 0.82       # passage-level match
    sentence_match_threshold: float = 0.88    # single-sentence match
    sentence_support_threshold: float = 0.55  # min sentence cosine inside a matched passage
    verbatim_jaccard: float = 0.80
    near_verbatim_jaccard: float = 0.50

    # Boilerplate / shared template detection
    boilerplate_enabled: bool = True
    boilerplate_similarity: float = 0.92
    boilerplate_min_docs: int = 3

    # AI-likelihood heuristic
    ai_min_words: int = 80

    # Risk banding
    risk_high_similarity_pct: float = 25.0
    risk_medium_similarity_pct: float = 8.0
    risk_ai_flag_pct: float = 70.0

    # Reporting
    max_matches_in_markdown: int = 10

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if path is None:
            return cfg
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        for key, value in data.items():
            setattr(cfg, key, value)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
