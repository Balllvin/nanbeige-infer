#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${BIN:-${SCRIPT_DIR}/build/nanbeige-vk}"
if [[ ! -x "$BIN" ]]; then
  "${SCRIPT_DIR}/build.sh"
fi

MODEL="${MODEL:-/home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf}"
CTX="${CTX:-65536}"       # 65536 = 1x64K, 2x32K, 4x16K, 8x8K; 81920 = 1x80K; 98304 = 1x96K
NP="${NP:-2}"             # Concurrent sequence slots
PORT="${PORT:-8201}"
HOST="${HOST:-127.0.0.1}"
DRAFT="${DRAFT:-none}"    # Optional DFlash2 GGUF path, "ngram", or "none"
ALIAS="${ALIAS:-nanbeige4.3-3b-arete-qad-q4}"

ARGS=(
  --model "$MODEL"
  --ctx "$CTX"
  --np "$NP"
  --draft "$DRAFT"
  --model-alias "$ALIAS"
  --host "$HOST"
  --port "$PORT"
  --serve
)
if [[ "${NO_PREFIX_CACHE:-0}" == "1" ]]; then
  ARGS+=(--no-prefix-cache)
fi
if [[ -n "${LORA_ADAPTER:-}" ]]; then
  ARGS+=(--lora-adapter "$LORA_ADAPTER")
fi

exec "$BIN" "${ARGS[@]}" "$@"
