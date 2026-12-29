#!/usr/bin/env bash
# Headless OpenAI-compatible API for OpenCode on the LocalMaxxer fork.
#
#   ./scripts-headless/run-api.sh
# Env:
#   PORT=8789        listen port (8787 is taken by limitesd on this box)
#   CTX=524288       context window (host-KV memory grows with real context use)
#   LMX_KV_HOST=1    KV pages in host RAM (512K on 8 GB VRAM); 0/unset = stock behaviour
#   LMX_NOTURBO=1    disable the Turbo drafter (needed on 6 GB RTX 2060; leave unset on 3070)
#   LMX_MARGIN_MB=400  VRAM safety margin (default 800)
#   LMX_KV_PREALLOC=N  test only: allocate host KV for N tokens at every session start
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export LMX_MODELS="${LMX_MODELS:-$HOME/.local/share/LocalMaxxer/models}"
export LMX_KV_HOST="${LMX_KV_HOST:-1}"
export LMX_MARGIN_MB="${LMX_MARGIN_MB:-400}"
PORT="${PORT:-8789}"
CTX="${CTX:-524288}"
MODEL="${MODEL:-qwen4-35b-a3b}"
exec "$HERE/engine/target/release/lmx-engine" api --port "$PORT" --model "$MODEL" --variant "${VARIANT:-sc117-ud-q4_k_m}" --context "$CTX" --idle-mins 0 "$@"
