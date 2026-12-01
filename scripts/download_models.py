"""Pre-download every model the pipeline uses into the Hugging Face cache.

Only the weights, config and tokenizer files are fetched (about 580 MB total):
    sentence-transformers/all-MiniLM-L6-v2   ~90 MB   embeddings
    Systran/faster-whisper-base               ~145 MB  speech recognition
    distilgpt2                                ~355 MB  perplexity for AI-likelihood

Usage:
    python scripts/download_models.py [--whisper base]
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS is more reliable behind proxies

from huggingface_hub import snapshot_download  # noqa: E402

MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": ["*.json", "*.txt", "model.safetensors",
                                               "1_Pooling/*"],
    "distilgpt2": ["config.json", "generation_config.json", "tokenizer.json", "vocab.json",
                   "merges.txt", "model.safetensors"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download pipeline models")
    ap.add_argument("--whisper", default="base", help="faster-whisper size: tiny, base, small")
    args = ap.parse_args()
    MODELS[f"Systran/faster-whisper-{args.whisper}"] = ["*"]
    for repo, patterns in MODELS.items():
        path = snapshot_download(repo, allow_patterns=patterns)
        print(f"ok  {repo} -> {path}")


if __name__ == "__main__":
    main()
