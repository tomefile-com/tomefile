#!/usr/bin/env bash
set -euo pipefail

if command -v tomefile >/dev/null 2>&1; then
  exec tomefile install-llama "$@"
fi

echo "tomefile is not on PATH. Install the package first:" >&2
echo "  pip install tomefile" >&2
echo "  tomefile install-llama" >&2
exit 1
