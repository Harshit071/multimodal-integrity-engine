"""Run the integrity pipeline over a folder of submissions.

Example:
    python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multimodal submission integrity checker")
    ap.add_argument("--input_dir", type=Path, default=ROOT / "sample_submissions",
                    help="Folder of .pdf/.docx/.mp4 (and other media/text) submissions")
    ap.add_argument("--output_dir", type=Path, default=ROOT / "reports",
                    help="Where JSON/Markdown reports are written")
    ap.add_argument("--reference_dir", type=Path, default=ROOT / "reference_corpus",
                    help="Local reference knowledge base used as the 'web' source")
    ap.add_argument("--template_file", type=Path, default=None,
                    help="Optional text file with the official case prompt to discount")
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--no_ai", action="store_true", help="Skip the AI-likelihood model")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "faster_whisper",
                  "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=FutureWarning)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if not args.input_dir.is_dir():
        logging.error("Input directory not found: %s", args.input_dir)
        return 2

    from integrity.config import Config
    from integrity.pipeline import IntegrityPipeline
    from integrity.report import write_reports

    cfg = Config.load(args.config if args.config and args.config.exists() else None)
    t0 = time.perf_counter()
    pipe = IntegrityPipeline(cfg, enable_ai=not args.no_ai)
    results, subs, refs = pipe.run(args.input_dir, args.reference_dir, args.template_file)
    summary = write_reports(results, subs.docs, refs.docs if refs else {}, cfg,
                            args.output_dir)
    elapsed = time.perf_counter() - t0

    print(f"\nProcessed {summary['documents']} files ({summary['evaluated']} evaluated) "
          f"in {elapsed:.1f}s. Reports: {args.output_dir}")
    for r in summary["results"]:
        ai = r["ai_generated_probability"]
        print(f"  {r['risk']:<14} peer {r['peer_similarity_percentage']:5.1f}%  "
              f"ext {r['external_similarity_percentage']:5.1f}%  "
              f"ai {'  n/a' if ai is None else f'{ai:5.1f}'}%  {r['document_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
