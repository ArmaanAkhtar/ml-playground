#!/usr/bin/env bash
# One-time setup for macOS / Linux. Run from the project folder: bash setup.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
echo
echo "Setup complete. Start the app with:"
echo "    source .venv/bin/activate"
echo "    streamlit run app.py"
