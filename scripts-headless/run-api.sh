#!/usr/bin/env bash
# Headless OpenAI-compatible API for OpenCode on the LocalMaxxer fork.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export LMX_MODELS="${LMX_MODELS:-$HOME/.local/share/LocalMaxxer/models}"
export LMX_KV_HOST="${LMX_KV_HOST:-1}"
PORT="${PORT:-8787}"
CTX="${CTX:-524288}"
MODEL="${MODEL:-qwen4-35b-a3b}"
exec "$HERE/engine/target/release/lmx-engine" api --port "$PORT" --model "$MODEL" --context "$CTX" --idle-mins 0 "$@"
