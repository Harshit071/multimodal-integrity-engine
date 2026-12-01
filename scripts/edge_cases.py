"""Hidden-edge-case probe and collusion-ring experiment.

Builds a throwaway folder of awkward inputs, runs the pipeline on it, and
prints one line per file. Then runs the collusion-ring experiment from
EVALUATION.md (failure case 1) with and without the mitigation.

Usage:
    python scripts/edge_cases.py [--work_dir /tmp/integrity_edge]
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import dataset_content as C  # noqa: E402
import pymupdf  # noqa: E402
from build_dataset import write_docx, write_pdf  # noqa: E402

from integrity.config import Config  # noqa: E402
from integrity.pipeline import IntegrityPipeline  # noqa: E402

RING_FILLER = [
    ("Our view is that the cooperative should first fix route planning for its milk "
     "vans, since late deliveries are the top complaint from shop owners we spoke to.",
     "We would pilot this in the northern district where twelve routes overlap."),
    ("The team focused on pricing. A two-litre family pack priced just under the "
     "nearest private brand would protect volume without a margin war.",
     "We tested three price points with forty shoppers at a weekly market."),
    ("We think member communication is the weak spot. Farmers learn about board "
     "decisions from rumours, which makes any new product look like a threat.",
     "A monthly village meeting run by field officers would fix most of this."),
]


def build_edge_folder(out: Path) -> None:
    write_pdf(out / "Pair Copy UPPER.PDF", [[C.SUB02_PARAGRAPHS[2], C.SUB02_PARAGRAPHS[3]]])
    (out / "nested").mkdir()
    write_docx(out / "nested" / "pair_src.docx",
               [C.SUB02_PARAGRAPHS[2], C.SUB02_PARAGRAPHS[3], C.SUB03_PARAGRAPHS[2]])
    (out / "notes.txt").write_text("Plain text submission. " + C.SUB03_PARAGRAPHS[4])
    (out / "legacy.doc").write_bytes(b"\xd0\xcf\x11\xe0 old word file")
    d = pymupdf.open()
    d.new_page()
    d.save(str(out / "image_only.pdf"))
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "secret text " * 20)
    d.save(str(out / "locked.pdf"), encryption=pymupdf.PDF_ENCRYPT_AES_256,
           user_pw="x", owner_pw="y")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=320x240:r=10", "-f", "lavfi", "-i",
                    "anullsrc=r=16000:cl=mono", "-t", "8", "-c:v", "libx264", "-c:a", "aac",
                    "-shortest", str(out / "silent_audio.mp4")], check=True)
    (out / "truncated.mp4").write_bytes(
        (ROOT / "sample_submissions" / "pitch_13.mp4").read_bytes()[:4000])


def build_ring_folder(out: Path) -> Path:
    """Seven case submissions plus three students who all paste the same
    paragraph from submission_04.docx into otherwise original answers."""
    for name in ["submission_01.pdf", "submission_02.pdf", "submission_03.docx",
                 "submission_04.docx", "submission_05.pdf", "submission_06.docx",
                 "submission_07.docx"]:
        shutil.copy(ROOT / "sample_submissions" / name, out / name)
    stolen = C.SUB04_PARAGRAPHS[2]
    for tag, (intro, outro) in zip("abc", RING_FILLER):
        write_docx(out / f"ring_{tag}.docx", [intro, stolen, outro])
    prompt = out.parent / "case_prompt.txt"
    prompt.write_text(C.CASE_PROMPT)
    return prompt


def show(results) -> None:
    for r in sorted(results, key=lambda r: r.doc.doc_id):
        print(f"  {r.doc.doc_id:24} {r.doc.status.value:18} {r.risk:14} "
              f"peer={r.peer_pct:5.1f}%  template_sents={r.boilerplate_sentences:2d}  "
              f"{r.doc.message[:60]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)
    warnings.filterwarnings("ignore")
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="integrity_edge_"))
    shutil.rmtree(work, ignore_errors=True)
    (work / "edge").mkdir(parents=True)
    (work / "ring").mkdir()

    cfg = Config.load(ROOT / "config.yaml")
    pipe = IntegrityPipeline(cfg, enable_ai=False)

    build_edge_folder(work / "edge")
    print("Edge cases:")
    show(pipe.run(work / "edge")[0])

    prompt = build_ring_folder(work / "ring")
    print("\nCollusion ring, default settings (template = sentence in >= 3 docs):")
    show(pipe.run(work / "ring")[0])
    cfg.boilerplate_min_docs = 8
    print("\nCollusion ring, mitigation (--template_file + boilerplate_min_docs: 8):")
    show(pipe.run(work / "ring", template_file=prompt)[0])
    print(f"\nWork dir: {work}")


if __name__ == "__main__":
    main()
