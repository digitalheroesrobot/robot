#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "The painting app virtualenv is missing or broken: $PYTHON" >&2
    echo "Recreate .venv and install dependencies from requirements.txt." >&2
    exit 1
fi

cd "$SCRIPT_DIR"
exec "$PYTHON" -m app.main
