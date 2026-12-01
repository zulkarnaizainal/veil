#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"

PYTHON=
for candidate in python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
        "$candidate" -c 'import sys; raise SystemExit(not ((3, 11) <= sys.version_info[:2] < (3, 15)))' 2>/dev/null; then
        PYTHON=$candidate
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "Python 3.11 or newer (before 3.15) is required. Install Python and try again." >&2
    exit 1
fi

if ! "$PYTHON" -c 'import tkinter' 2>/dev/null; then
    echo "Tkinter is missing. Install your distribution's Tkinter package and retry." >&2
    echo "For Debian/Ubuntu, try: sudo apt install python3-tk" >&2
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    "$PYTHON" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --prefer-binary \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    -r requirements.txt
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/python -m pip install -r requirements-detector.txt

echo
echo "Installation complete. Start Veil with: ./run_linux.sh"
