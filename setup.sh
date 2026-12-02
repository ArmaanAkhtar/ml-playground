#!/usr/bin/env bash
# One-time setup for macOS / Linux. Run from the project folder:  bash setup.sh
# Creates a virtual environment with Python 3.12 (or 3.11) and installs everything.
set -e

PY=""
for candidate in python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
    echo "Python 3.12 or 3.11 was not found. Install it (for example with Homebrew: brew install python@3.12)."
    exit 1
fi

echo "Using: $($PY --version)"
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
echo
echo "Setup complete. Start the app with:"
echo "    source .venv/bin/activate"
echo "    streamlit run app.py"
