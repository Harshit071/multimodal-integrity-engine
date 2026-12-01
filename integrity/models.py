"""Core data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    OK = "ok"
    EMPTY_FILE = "empty_file"
    CORRUPTED = "corrupted"
    NO_TEXT = "no_text"
    NO_AUDIO = "no_audio_track"
    EMPTY_TRANSCRIPT = "empty_transcript"
    INSUFFICIENT_TEXT = "insufficient_text"
    UNSUPPORTED = "unsupported_format"


class Modality(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TEXT = "text"
    AUDIO = "audio"  # any media file whose audio track is transcribed

    @property
    def family(self) -> str:
        """Text-like documents vs spoken media. Used to label cross-modal matches."""
        return "spoken" if self is Modality.AUDIO else "written"


@dataclass
class Block:
    """A raw unit of extracted text with its source location."""

    text: str
    page: int | None = None
    paragraph: int | None = None
    start: float | None = None  # seconds, media only
    end: float | None = None


@dataclass
class Sentence:
    doc_id: str
    idx: int
    text: str
    page: int | None = None
    paragraph: int | None = None
    start: float | None = None
    end: float | None = None
    boilerplate: bool = False

    @property
    def n_words(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    doc_id: str
    idx: int
    sentence_ids: list[int]
    text: str


@dataclass
class Document:
    doc_id: str
    path: str
    modality: Modality | None
    status: Status = Status.OK
    message: str = ""
    page_estimated: bool = False
    sentences: list[Sentence] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is Status.OK

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)
