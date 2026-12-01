"""Multimodal submission integrity and plagiarism detection engine."""

import os as _os

# PyTorch and FAISS each ship their own OpenMP runtime on macOS; loading both in
# one process segfaults unless duplicate runtimes are allowed. Single-threaded
# OpenMP keeps FAISS deterministic and is fast enough at this corpus size.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "1.0.0"
