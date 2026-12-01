"""Plain text / Markdown extraction (used mainly for the reference corpus)."""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Block


def extract_text(path: Path) -> tuple[list[Block], dict]:
    raw = path.read_bytes().decode("utf-8", errors="replace")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    blocks = [Block(text=re.sub(r"^#+\s*", "", p), paragraph=i)
              for i, p in enumerate(paragraphs, start=1)]
    return blocks, {}
