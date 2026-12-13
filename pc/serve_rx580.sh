#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf}"
BIN_DIR="${BIN_DIR:-/home/balllvin/.local/share/crystal-listen/bin}"
CTX="${CTX:-65536}"      # 65536 = 1x64K, 2x32K, 4x16K, or 8x8K (fits in ~6.0 GiB / 8 GiB RX 580)
NP="${NP:-2}"            # Number of concurrent slots (1 for 1x64K, 2 for 2x32K, 4 for 4x16K)
PORT="${PORT:-8201}"
HOST="${HOST:-127.0.0.1}"
DRAFT="${DRAFT:-}"       # Optional path to Nanbeige4.3-3B-Dflash2 GGUF

EXTRA=()
if [[ -n "$DRAFT" ]]; then
  EXTRA+=(-md "$DRAFT" -ngld 99 --draft-max 3 -ctkd f16 -ctvd f16)
fi

export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
exec "${BIN_DIR}/llama-server" \
  -m "$MODEL" \
  --alias nanbeige4.3-3b-arete-qad-q4 \
  -ngl 99 \
  -c "$CTX" \
  -np "$NP" \
  -fa 1 \
  -ctk q4_0 \
  -ctv q4_0 \
  -b 2048 \
  -ub 512 \
  --jinja \
  --host "$HOST" \
  --port "$PORT" \
  --no-webui \
  "${EXTRA[@]}"
