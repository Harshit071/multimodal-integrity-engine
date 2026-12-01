"""Audio/video transcription: ffprobe check, ffmpeg audio extraction, Whisper ASR.

Uses faster-whisper (a CTranslate2 port of OpenAI Whisper with identical
weights) because it is 3 to 4x faster on CPU and needs no PyTorch at runtime.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from ..config import Config
from ..models import Block, Status
from .errors import ExtractionError

log = logging.getLogger(__name__)


def _require(binary: str) -> str:
    found = shutil.which(binary)
    if not found:
        raise ExtractionError(Status.CORRUPTED, f"'{binary}' not found on PATH; "
                                                "install ffmpeg to process media files")
    return found


def probe(path: Path) -> dict:
    """Return ffprobe stream/format info or raise ExtractionError if unreadable."""
    proc = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams",
         "-show_format", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise ExtractionError(Status.CORRUPTED,
                              f"ffprobe cannot read media: {proc.stderr.strip()[:200]}")
    return json.loads(proc.stdout or "{}")


@lru_cache(maxsize=2)
def _whisper(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    log.info("Loading Whisper model '%s' (%s, %s)", model_name, device, compute_type)
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def extract_media(path: Path, cfg: Config) -> tuple[list[Block], dict]:
    info = probe(path)
    audio_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    duration = float(info.get("format", {}).get("duration") or 0.0)
    meta = {"duration_seconds": round(duration, 2)}
    if not audio_streams:
        raise ExtractionError(Status.NO_AUDIO, "Media file has no audio track to transcribe")

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        cmd = [_require("ffmpeg"), "-y", "-loglevel", "error", "-i", str(path), "-vn",
               "-ac", "1", "-ar", "16000", "-t", str(cfg.max_media_seconds), str(wav)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not wav.exists():
            raise ExtractionError(Status.CORRUPTED,
                                  f"ffmpeg audio extraction failed: {proc.stderr.strip()[:200]}")
        if duration > cfg.max_media_seconds:
            log.warning("%s is %.0fs long; only the first %ds are transcribed",
                        path.name, duration, cfg.max_media_seconds)
            meta["truncated_at_seconds"] = cfg.max_media_seconds

        device = "cpu" if cfg.device == "mps" else cfg.device  # CTranslate2 has no MPS
        model = _whisper(cfg.whisper_model, device, cfg.whisper_compute_type)
        segments, asr_info = model.transcribe(str(wav), language=cfg.whisper_language,
                                              vad_filter=True, beam_size=5)
        blocks = [Block(text=s.text, start=s.start, end=s.end, paragraph=i)
                  for i, s in enumerate(segments, start=1) if s.text.strip()]

    meta.update({"asr_model": f"whisper-{cfg.whisper_model}",
                 "asr_language": asr_info.language,
                 "asr_language_probability": round(asr_info.language_probability, 3)})
    if not blocks:
        raise ExtractionError(Status.EMPTY_TRANSCRIPT,
                              "Audio track contains no detectable speech")
    return blocks, meta
