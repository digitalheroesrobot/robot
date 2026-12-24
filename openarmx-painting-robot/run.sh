#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ROS, MoveIt and the analysis UI emit UTF-8 diagnostic text even when the
# desktop or terminal inherited an ASCII locale.
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

# Prefer an explicit interpreter, then the active/local app environment.
# A user who installed the application dependencies in system Python does
# not need to recreate a venv. Probe imports before launching the UI.
candidates=()
if [[ -n "${OPENARMX_APP_PYTHON:-}" ]]; then
    candidates+=("$OPENARMX_APP_PYTHON")
else
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        candidates+=("$VIRTUAL_ENV/bin/python")
    fi
    candidates+=("$SCRIPT_DIR/venv/bin/python" "$SCRIPT_DIR/.venv/bin/python" /usr/bin/python3 python3)
fi

PYTHON=""
for candidate in "${candidates[@]}"; do
    resolved="$(command -v -- "$candidate" 2>/dev/null || true)"
    if [[ -z "$resolved" || ! -x "$resolved" ]]; then
        continue
    fi
    if diagnostic="$("$resolved" -c 'import numpy, scipy, trimesh, pyvista, pyvistaqt, PySide6, OCP' 2>&1)"; then
        PYTHON="$resolved"
        break
    fi
    echo "[PAINTING APP] $resolved is not ready: $diagnostic" >&2
done

if [[ -z "$PYTHON" ]]; then
    echo "No usable Python interpreter with the painting app dependencies was found." >&2
    echo "Use OPENARMX_APP_PYTHON=/path/to/python, or create an app virtualenv:" >&2
    echo "  /usr/bin/python3 -m venv \"$SCRIPT_DIR/venv\"" >&2
    echo "  \"$SCRIPT_DIR/venv/bin/python\" -m pip install -r \"$SCRIPT_DIR/requirements.txt\"" >&2
    exit 1
fi

echo "[PAINTING APP] Python: $PYTHON"
cd "$SCRIPT_DIR"
exec "$PYTHON" -m app.main
