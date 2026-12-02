#!/usr/bin/env bash
# One-command setup: virtualenv, dependencies, model weights.
# Usage: ./setup.sh            (then: source .venv/bin/activate)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required (pinned numpy/torch need it). Try: PYTHON=python3.11 ./setup.sh"'
command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg not found. Install it (brew install ffmpeg / apt install ffmpeg) to process MP4 files."

VENV="${VENV:-.venv}"
"$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r requirements.txt
"$VENV/bin/python" scripts/download_models.py
echo
echo "Done. Run:  $VENV/bin/python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports"
