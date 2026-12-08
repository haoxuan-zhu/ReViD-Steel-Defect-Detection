#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
ENV_DIR="${1:-.venv}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-requirements.txt}"
EXPECTED_PYTHON="3.11.18"
if [ "$(basename "$REQUIREMENTS_FILE")" = "requirements-prefix.txt" ]; then EXPECTED_PYTHON="3.11.13"; fi
"$PYTHON_BIN" -c 'import platform,sys; assert platform.python_version()==sys.argv[1], "Expected Python "+sys.argv[1]+"; found "+platform.python_version()' "$EXPECTED_PYTHON"
if [ -e "$ENV_DIR" ]; then echo "Environment path already exists: $ENV_DIR" >&2; exit 2; fi
"$PYTHON_BIN" -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install -r "$REQUIREMENTS_FILE"
"$ENV_DIR/bin/python" -m pip check
