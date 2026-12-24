#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export GGML_METAL_SPIN_MS=20
export GGML_METAL_KEEPALIVE_MS=500
export GGML_METAL_N_CB=2
export GGML_METAL_BINARCHIVE_PATH="${GGML_METAL_BINARCHIVE_PATH:-$HOME/.local/share/qwen4-engine/run/qwen4_g15s.binarchive}"
export GGML_METAL_BITPLANE_LMHEAD=1
export GGML_METAL_BITPLANE_MARGIN=0.0
export LLAMA_MMAP_PREFAULT_THREADS=6
export LLAMA_PLE_CACHE=1
export LLAMA_QSA_COMPACT_IDX=0
export LLAMA_QSA_IDX_TYPE=q4_0
export LLAMA_DFLASH2_BLOCK_SIZE="${LLAMA_DFLASH2_BLOCK_SIZE:-12}"
export LLAMA_DFLASH2_TAU="${LLAMA_DFLASH2_TAU:-0.22}"
export LLAMA_DFLASH2_CONF_TEMP="${LLAMA_DFLASH2_CONF_TEMP:-1.00}"
export LLAMA_DFLASH2_ADAPTIVE=0
export LLAMA_DFLASH2_BYPASS=0

exec "$ROOT/bin/flashcua_aim" \
  --visible \
  --size "${FLASHCUA_SIZE:-448x256}" \
  --coords 999 \
  --rlt "${FLASHCUA_RLT:-32}" \
  --row-ckpt \
  --draft \
  "$@"
