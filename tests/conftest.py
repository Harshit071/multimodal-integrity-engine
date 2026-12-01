import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from integrity.config import Config  # noqa: E402
from integrity.embeddings import HashingEmbedder  # noqa: E402


@pytest.fixture
def cfg() -> Config:
    # The hashing embedder measures word overlap, not meaning, so thresholds
    # are set for lexical matching. Model-based behaviour is covered by
    # scripts/evaluate.py.
    c = Config()
    c.chunk_max_tokens = 40
    c.chunk_candidate_threshold = 0.3
    c.chunk_match_threshold = 0.9
    c.sentence_match_threshold = 0.9
    c.min_document_words = 5
    return c


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()
