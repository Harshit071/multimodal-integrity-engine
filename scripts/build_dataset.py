"""Render the synthetic evaluation dataset into sample_submissions/.

Creates 6 PDFs, 6 DOCX files and 3 MP4 clips, the local reference knowledge
base (reference_corpus/) and the ground-truth manifest.

MP4 generation needs ffmpeg plus a text-to-speech engine: macOS ``say`` is used
when present, otherwise ``espeak-ng``. The generated files are committed to the
repository, so you only need this script to rebuild them.

Usage:
    python scripts/build_dataset.py [--out sample_submissions] [--kb reference_corpus]
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf as fitz
from docx import Document
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_content as C  # noqa: E402

PAGE = fitz.paper_rect("a4")
MARGIN = 72


def _is_heading(text: str) -> bool:
    return len(text) < 70 and not text.rstrip().endswith(".")


def write_pdf(path: Path, page_groups: list[list[str]], header: str | None = None,
              footer: bool = False) -> None:
    """Flow each group of paragraphs onto fresh pages; optionally stamp header/footer."""
    tmp = path.with_suffix(".tmp.pdf")
    writer = fitz.DocumentWriter(str(tmp))
    where = PAGE + (MARGIN, MARGIN, -MARGIN, -MARGIN)
    for group in page_groups:
        body = "".join(
            f"<h3>{html.escape(p)}</h3>" if _is_heading(p) else f"<p>{html.escape(p)}</p>"
            for p in group
        )
        story = fitz.Story(html=body, user_css="p {font-size: 11pt; line-height: 1.4;} "
                                                 "h3 {font-size: 13pt;}")
        more = True
        while more:
            dev = writer.begin_page(PAGE)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
    writer.close()

    doc = fitz.open(str(tmp))
    n = doc.page_count
    for i, page in enumerate(doc):
        if header:
            page.insert_text((MARGIN, 40), header, fontsize=9, color=(0.4, 0.4, 0.4))
        if footer:
            page.insert_text((PAGE.width / 2 - 25, PAGE.height - 30), f"Page {i + 1} of {n}",
                             fontsize=9, color=(0.4, 0.4, 0.4))
    doc.save(str(path))
    doc.close()
    tmp.unlink()


def write_docx(path: Path, paragraphs: list[str], header: str | None = None) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.size = Pt(11)
    if header:
        doc.sections[0].header.paragraphs[0].text = header
    for p in paragraphs:
        if _is_heading(p):
            doc.add_heading(p, level=2)
        else:
            doc.add_paragraph(p)
    doc.save(str(path))


def _tts(text: str, voice: str, wav: Path) -> None:
    if shutil.which("say"):
        aiff = wav.with_suffix(".aiff")
        subprocess.run(["say", "-v", voice, "-r", "165", "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), str(wav)],
                       check=True)
    elif shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", "-s", "150", "-w", str(wav), text], check=True)
    else:
        raise RuntimeError("No TTS engine found (need macOS `say` or `espeak-ng`).")


def write_mp4(path: Path, text: str | None, voice: str = "Samantha",
              silent_seconds: int = 12) -> None:
    color = "color=c=0x1f2937:s=640x360:r=15"
    if text is None:  # video stream only, no audio track
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", color,
                        "-t", str(silent_seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-an", str(path)], check=True)
        return
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "speech.wav"
        _tts(text, voice, wav)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", color,
                        "-i", str(wav), "-shortest", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", str(path)],
                       check=True)


def build(out: Path, kb: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kb.mkdir(parents=True, exist_ok=True)

    for name, (title, paras) in C.REFERENCE_CORPUS.items():
        (kb / name).write_text(f"# {title}\n\n" + "\n\n".join(paras) + "\n", encoding="utf-8")

    write_pdf(out / "submission_01.pdf", C.SUB01_PAGES,
              header="Riverbend Case Challenge 2026 | Team Kite | Confidential", footer=True)
    write_pdf(out / "submission_02.pdf", [C.SUB02_PARAGRAPHS], footer=True)
    write_docx(out / "submission_03.docx", C.SUB03_PARAGRAPHS, header="Team Kestrel")
    write_docx(out / "submission_04.docx", C.SUB04_PARAGRAPHS)
    write_pdf(out / "submission_05.pdf", [C.SUB05_PARAGRAPHS])
    write_docx(out / "submission_06.docx", C.SUB02_PARAGRAPHS)
    write_docx(out / "submission_07.docx", C.SUB07_PARAGRAPHS)
    write_pdf(out / "submission_08.pdf", [C.SUB08_PARAGRAPHS], footer=True)
    write_docx(out / "submission_09.docx", C.SUB09_PARAGRAPHS)
    write_pdf(out / "submission_10.pdf", [C.SUB10_PARAGRAPHS])
    (out / "submission_11.pdf").write_bytes(b"")  # zero-byte PDF
    (out / "submission_12.docx").write_bytes(b"PK\x03\x04" + b"\x00corrupted-archive" * 8)
    write_mp4(out / "pitch_13.mp4", C.PITCH13_SCRIPT, voice="Daniel")
    write_mp4(out / "pitch_14.mp4", C.PITCH14_SCRIPT, voice="Rishi")
    write_mp4(out / "pitch_15.mp4", None)

    manifest = {
        "description": "Ground truth for the synthetic evaluation set. All text is synthetic.",
        "shared_template": {
            "text": C.CASE_PROMPT,
            "present_in": ["submission_01.pdf", "submission_02.pdf", "submission_03.docx",
                           "submission_04.docx", "submission_05.pdf", "submission_06.docx",
                           "submission_07.docx"],
            "note": "Benign boilerplate. Must not count as plagiarism (Scenario 4).",
        },
        "files": {
            "submission_01.pdf": {"modality": "pdf", "origin": "original",
                                  "notes": "3 pages, running header and page footer. "
                                           "Page 2 paragraph is read aloud in pitch_13.mp4."},
            "submission_02.pdf": {"modality": "pdf", "origin": "original"},
            "submission_03.docx": {"modality": "docx", "origin": "original"},
            "submission_04.docx": {"modality": "docx", "origin": "original"},
            "submission_05.pdf": {"modality": "pdf", "origin": "original"},
            "submission_06.docx": {"modality": "docx", "origin": "exact_copy",
                                   "notes": "Word-for-word copy of submission_02.pdf."},
            "submission_07.docx": {"modality": "docx", "origin": "paraphrase",
                                   "notes": "Synonym and restructure paraphrase of "
                                            "submission_03.docx."},
            "submission_08.pdf": {"modality": "pdf", "origin": "external_copy",
                                  "notes": "Two paragraphs copied verbatim from "
                                           "reference_corpus/supply_chain_resilience.md."},
            "submission_09.docx": {"modality": "docx", "origin": "ai_generated"},
            "submission_10.pdf": {"modality": "pdf", "origin": "ai_generated"},
            "submission_11.pdf": {"modality": "pdf", "origin": "degraded",
                                  "notes": "Zero-byte file."},
            "submission_12.docx": {"modality": "docx", "origin": "degraded",
                                   "notes": "Corrupted ZIP container."},
            "pitch_13.mp4": {"modality": "mp4", "origin": "cross_modal_copy",
                             "notes": "British English TTS reading submission_01.pdf page 2."},
            "pitch_14.mp4": {"modality": "mp4", "origin": "original",
                             "notes": "Indian English TTS, original content."},
            "pitch_15.mp4": {"modality": "mp4", "origin": "degraded",
                             "notes": "Video stream only, no audio track."},
        },
        "ai_generated": ["submission_09.docx", "submission_10.pdf"],
        "degraded": ["submission_11.pdf", "submission_12.docx", "pitch_15.mp4"],
        "peer_pairs": [
            {"a": "submission_02.pdf", "b": "submission_06.docx", "relation": "exact_copy"},
            {"a": "submission_03.docx", "b": "submission_07.docx", "relation": "paraphrase"},
            {"a": "submission_01.pdf", "b": "pitch_13.mp4", "relation": "cross_modal_copy",
             "a_location": {"page": 2}},
        ],
        "external_pairs": [
            {"document": "submission_08.pdf", "reference": "supply_chain_resilience.md",
             "relation": "external_copy"},
        ],
        "expected_risk": {
            "submission_01.pdf": "MEDIUM", "submission_02.pdf": "HIGH",
            "submission_03.docx": "HIGH", "submission_04.docx": "LOW",
            "submission_05.pdf": "LOW", "submission_06.docx": "HIGH",
            "submission_07.docx": "HIGH", "submission_08.pdf": "HIGH",
            "submission_09.docx": "MEDIUM", "submission_10.pdf": "MEDIUM",
            "pitch_13.mp4": "HIGH", "pitch_14.mp4": "LOW",
            "submission_11.pdf": "NOT_EVALUATED", "submission_12.docx": "NOT_EVALUATED",
            "pitch_15.mp4": "NOT_EVALUATED",
        },
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"Wrote {len(manifest['files'])} files to {out} and "
          f"{len(C.REFERENCE_CORPUS)} references to {kb}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=root / "sample_submissions")
    ap.add_argument("--kb", type=Path, default=root / "reference_corpus")
    args = ap.parse_args()
    build(args.out, args.kb)


if __name__ == "__main__":
    main()
