#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "Veil is not installed yet. Run ./install_linux.sh first." >&2
    exit 1
fi

exec .venv/bin/python stego_gui.py
