import shutil
import subprocess
from pathlib import Path

import pymupdf
import pytest
from build_dataset import write_docx, write_pdf

from integrity.extractors import extract_document
from integrity.models import Status

PARA = ("Riverbend should acquire the oat milk start-up because building a plant "
        "in-house would take eighteen months and cost more.")


def test_pdf_strips_running_header_and_page_footer(tmp_path, cfg):
    path = tmp_path / "r.pdf"
    write_pdf(path, [[PARA], [PARA.replace("acquire", "buy")], [PARA]],
              header="Case Challenge | Team Kite", footer=True)
    doc = extract_document(path, cfg)
    assert doc.ok
    assert "Team Kite" not in doc.text and "Page 1 of 3" not in doc.text
    assert sorted({s.page for s in doc.sentences}) == [1, 2, 3]
    assert doc.meta["header_footer_blocks_removed"] == 6


def test_docx_reads_body_and_ignores_section_header(tmp_path, cfg):
    path = tmp_path / "r.docx"
    write_docx(path, ["Heading", PARA], header="Confidential header")
    doc = extract_document(path, cfg)
    assert doc.ok and "Confidential" not in doc.text and doc.page_estimated


@pytest.mark.parametrize("name,payload,status", [
    ("empty.pdf", b"", Status.EMPTY_FILE),
    ("broken.docx", b"PK\x03\x04garbage", Status.CORRUPTED),
    ("broken.pdf", b"%PDF-1.4 not really", Status.CORRUPTED),
    ("legacy.doc", b"\xd0\xcf\x11\xe0", Status.UNSUPPORTED),
    ("tiny.txt", b"Too short.", Status.INSUFFICIENT_TEXT),
])
def test_bad_inputs_become_flagged_documents(tmp_path, cfg, name, payload, status):
    path = tmp_path / name
    path.write_bytes(payload)
    doc = extract_document(path, cfg)
    assert doc.status is status and doc.message


def test_pdf_without_text_layer(tmp_path, cfg):
    path = tmp_path / "scan.pdf"
    d = pymupdf.open()
    d.new_page()
    d.save(str(path))
    doc = extract_document(path, cfg)
    assert doc.status is Status.NO_TEXT and "OCR" in doc.message


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_video_without_audio_track(tmp_path, cfg):
    path = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=64x64:r=5", "-t", "2", "-an", str(path)], check=True)
    doc = extract_document(path, cfg)
    assert doc.status is Status.NO_AUDIO


SAMPLE_VIDEO = Path(__file__).resolve().parent.parent / "sample_submissions" / "pitch_13.mp4"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not SAMPLE_VIDEO.exists(),
                    reason="ffmpeg or sample video missing")
def test_spoken_video_is_transcribed_with_timestamps(cfg):
    """Regression test: a broken PyAV/faster-whisper combination used to turn
    every spoken MP4 into status 'corrupted'. Downloads Whisper on first run."""
    pytest.importorskip("faster_whisper")
    doc = extract_document(SAMPLE_VIDEO, cfg)
    assert doc.status is Status.OK, doc.message
    assert "oat milk" in doc.text.lower()
    assert doc.sentences[-1].end > 20  # 30 s clip, timestamps survive
