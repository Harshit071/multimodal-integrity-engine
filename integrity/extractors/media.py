"""Audio/video transcription: ffprobe check, ffmpeg audio extraction, Whisper ASR.

Uses faster-whisper (a CTranslate2 port of OpenAI Whisper with identical
weights) because it is 3 to 4x faster on CPU and needs no PyTorch at runtime.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import Config
from ..models import Block, Status
from .errors import ExtractionError

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # Whisper's expected input rate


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

    # ffmpeg decodes straight to 16 kHz mono float32 PCM and we hand Whisper the
    # array. Passing a file path would make faster-whisper decode it with PyAV,
    # whose API changes between releases (av 19 removed an argument that
    # faster-whisper 1.2.1 passes), so PyAV is never used for decoding here.
    cmd = [_require("ffmpeg"), "-nostdin", "-loglevel", "error", "-i", str(path), "-vn",
           "-ac", "1", "-ar", str(SAMPLE_RATE), "-t", str(cfg.max_media_seconds),
           "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, timeout=300)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[:200]
        raise ExtractionError(Status.CORRUPTED, f"ffmpeg audio extraction failed: {err}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if duration > cfg.max_media_seconds:
        log.warning("%s is %.0fs long; only the first %ds are transcribed",
                    path.name, duration, cfg.max_media_seconds)
        meta["truncated_at_seconds"] = cfg.max_media_seconds
    if audio.size < SAMPLE_RATE // 10:  # under 0.1 s of samples
        raise ExtractionError(Status.EMPTY_TRANSCRIPT, "Audio track is empty")

    device = "cpu" if cfg.device == "mps" else cfg.device  # CTranslate2 has no MPS
    model = _whisper(cfg.whisper_model, device, cfg.whisper_compute_type)
    segments, asr_info = model.transcribe(audio, language=cfg.whisper_language,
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
