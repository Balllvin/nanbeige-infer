#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$DIR/build/libnanbeige_metal.dylib" ]]; then
  bash "$DIR/build.sh"
fi
exec /Users/alvin/.brainspa-venv/bin/python "$DIR/nanbeige_server.py" --port 8201 --dflash2 "$@"
