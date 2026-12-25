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
export LLAMA_DFLASH2_TAU="${LLAMA_DFLASH2_TAU:-0.08}"
export LLAMA_DFLASH2_CONF_TEMP="${LLAMA_DFLASH2_CONF_TEMP:-0.85}"
export LLAMA_DFLASH2_ADAPTIVE=0
export LLAMA_DFLASH2_BYPASS=0

has_flag() {
  local want="$1"; shift
  for arg in "$@"; do
    [[ "$arg" == "$want" ]] && return 0
  done
  return 1
}

# Single-GPU exclusivity guard (skipped for --list / --help)
if ! has_flag "--list" "$@" && ! has_flag "--help" "$@" && ! has_flag "-h" "$@"; then
  if command -v qwen4-ctl >/dev/null 2>&1; then
    ST="$(qwen4-ctl status 2>&1 || true)"
    if echo "$ST" | grep -q "active_reqs=[1-9]"; then
      echo "ERROR: prod :18440 has active_reqs > 0; aborting to preserve single-GPU exclusivity on 36 GB UMA." >&2
      exit 1
    fi
    if echo "$ST" | grep -q "engine   : WARM"; then
      echo "ERROR: prod :18440 is WARM; run 'qwen4-ctl sleep' first (or use run_reliability_eval.sh) to avoid 36 GB UMA double-allocation." >&2
      exit 1
    fi
  fi
fi

DRAFTER_V3="${FLASHCUA_DRAFTER:-/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-RIL-v3-Q8_0.gguf}"
ARGS=()
if [[ -n "${FLASHCUA_SIZE:-}" ]] && ! has_flag "--size" "$@" && ! has_flag "--adaptive-res" "$@"; then
  ARGS+=(--size "$FLASHCUA_SIZE")
fi
if [[ -n "${FLASHCUA_RLT:-}" ]] && ! has_flag "--rlt" "$@"; then
  ARGS+=(--rlt "$FLASHCUA_RLT")
fi
if [[ -f "$DRAFTER_V3" ]] && ! has_flag "--drafter" "$@" && ! has_flag "--no-draft" "$@"; then
  ARGS+=(--drafter "$DRAFTER_V3")
fi

exec "$ROOT/bin/flashcua_desktop" "${ARGS[@]}" "$@"
