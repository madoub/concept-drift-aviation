#!/usr/bin/env bash
set -euo pipefail

VENV_DIR=".venv"

echo "Setting up virtual environment in '$VENV_DIR'..."

if ! command -v python >/dev/null 2>&1; then
  echo "Python not found. Please install Python 3.8+ and ensure 'python' is on PATH." >&2
  exit 1
fi

python -m venv "$VENV_DIR"
echo "Virtual environment created at: $VENV_DIR"

if [ -f "$VENV_DIR/bin/activate" ]; then
  echo "Activating virtual environment..."
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  echo "Activation script not found; activate manually: source $VENV_DIR/bin/activate"
fi

python -m pip install --upgrade pip setuptools
pip install -r requirements.txt

echo "Installation complete. Activate the venv with: source $VENV_DIR/bin/activate"