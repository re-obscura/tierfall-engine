#!/usr/bin/env bash
# Headless OpenAI-compatible API for OpenCode (Tierfall engine).
#
#   ./scripts/run-api.sh                      # legacy 512K safe defaults
#   ./scripts/run-api.sh --profile 256k-zs    # fastest 256K profile (55.2 tok/s @ 252K on RTX 2060)
#   ./scripts/run-api.sh --profile 256k       # synchronous 256K profile
#   ./scripts/run-api.sh --profile 512k       # safe 512K synchronous profile
#
# Built-in Linux OOM protection (os::install_oom_guard): sets oom_score_adj=1000
# and runs a 500ms MemAvailable/RSS watchdog inside tierfall-engine (LMX_MEM_GUARD=0 to disable).
# Env:
#   PORT=8789        listen port (8787 is taken by limitesd on this box)
#   CTX=524288       context window (host-KV memory grows with real context use)
#   VARIANT=sc117-gsq-iq3_s  active model quant (default; set sc117-ud-iq4_xs to switch back)
#   LMX_IDX_CTX=524288  indexer/scratch allocation cap in tokens (default 524288 = 500K support;
#                    set 131072 for ~100K stop: saves ~277 MB VRAM and adds ~220 expert slots on IQ3_S)
#   LMX_KV_HOST=1    KV pages in host RAM (512K on 8 GB VRAM); 0/unset = stock behaviour
#   LMX_NOTURBO=1    disable the Turbo drafter (do NOT set: Turbo works on 2060 at 512K with margin 200)
#   LMX_DRAFTER=...  drafter dir under models/<model>/ (default: auto turbo-universal -> turbo-dari -> turbo)
#   LMX_DVOCAB=N     drafter head rows (default: full target vocab 248320; 65536 loses ~18% acceptance)
#   LMX_MARGIN_MB=200  VRAM safety margin (engine default 800; 200 lets Turbo fit at 512K on 2060: ~423 slots after arena fix)
#   LMX_COPY=1       n-gram copy-ahead drafts inside API tool calls (off: neutral with DFlash2, helps without drafter)
#   LMX_SPEC_STATS=1 log spec acceptance stats per API request
#   LMX_KV_PREALLOC=N  test only: allocate host KV for N tokens at every session start
#   LMX_NOMM8=1      disable two-pass int8 dense prefill (default on; bit-identical old path)
#   LMX_STREAM=0     heavy GPU cache misses handled by CPU experts (default 0); N>0 streams them to GPU via host BAR (old 48, slow on PCIe)
set -euo pipefail
# Prefer killing the inference engine rather than the desktop/editor on OOM.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
# Run the engine in a transient user scope with a hard memory cap so an OOM
# inside the engine can never take down the desktop/OpenCode service.
# Override with LMX_SCOPE=0, LMX_SCOPE_MAX/HIGH/SWAP (systemd unit sizes).
if [ -z "${LMX_SCOPE:-}" ] && command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
  export LMX_SCOPE=1
  exec systemd-run --user --quiet --scope \
    -p "MemoryHigh=${LMX_SCOPE_HIGH:-24G}" \
    -p "MemoryMax=${LMX_SCOPE_MAX:-26G}" \
    -p "MemorySwapMax=${LMX_SCOPE_SWAP:-6G}" \
    "$0" "$@"
fi
HERE="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${LMX_MODELS:-}" ]; then
  PROJECT_MODELS="$(cd "$HERE/.." && pwd)/models"
  if [ -d "$PROJECT_MODELS" ]; then
    export LMX_MODELS="$PROJECT_MODELS"
  elif [ -d "$HOME/.local/share/tierfall/models" ]; then
    export LMX_MODELS="$HOME/.local/share/tierfall/models"
  elif [ -d "$HOME/.local/share/LocalMaxxer/models" ]; then
    export LMX_MODELS="$HOME/.local/share/LocalMaxxer/models"
  else
    export LMX_MODELS="$HOME/.local/share/tierfall/models"
  fi
fi
# If --profile / PROFILE is provided, let tierfall-engine apply preset defaults
# instead of overriding them with legacy 512K script defaults.
HAS_PROFILE=0
if [ -n "${TIERFALL_PROFILE:-}" ] || [ -n "${PROFILE:-}" ]; then HAS_PROFILE=1; fi
for _a in "$@"; do
  if [ "$_a" = "--profile" ]; then HAS_PROFILE=1; fi
done
if [ "$HAS_PROFILE" = "0" ]; then
  export LMX_KV_HOST="${LMX_KV_HOST:-1}"
  export LMX_MARGIN_MB="${LMX_MARGIN_MB:-200}"
  export LMX_STREAM="${LMX_STREAM:-0}"
  export LMX_IDX_CTX="${LMX_IDX_CTX:-524288}"
  export LMX_DFCK="${LMX_DFCK:-4}"
  export LMX_ATTN_BATCH="${LMX_ATTN_BATCH:-1}"
  export LMX_KBLK_Q8="${LMX_KBLK_Q8:-1}"
  export LMX_NOZS="${LMX_NOZS:-1}"
  export LMX_MOE_M4="${LMX_MOE_M4:-1}"
  export LMX_MOE_CB8="${LMX_MOE_CB8:-1}"
  export LMX_MOE_CBK="${LMX_MOE_CBK:-1}"
  export LMX_DNB="${LMX_DNB:-auto}"
  export LMX_KQ_NATIVE="${LMX_KQ_NATIVE:-1}"
  export LMX_KQ5_NATIVE="${LMX_KQ5_NATIVE:-1}"
  export LMX_KVC_BLOCKS="${LMX_KVC_BLOCKS:-32768}"
fi
PORT="${PORT:-8789}"
# Only pass --context explicitly when CTX is set (or no profile is used):
# otherwise let --profile pick its own default context (256k* -> 262144).
CONTEXT_ARGS=()
if [ -n "${CTX:-}" ]; then
  CONTEXT_ARGS=(--context "$CTX")
elif [ "$HAS_PROFILE" = "0" ]; then
  CONTEXT_ARGS=(--context 524288)
fi
MODEL="${MODEL:-qwen4-35b-a3b}"
if [ -z "${LMX_DRAFTER:-}" ] && [ -z "${LMX_NOTURBO:-}" ]; then
  for d in turbo-universal turbo-dari turbo; do
    if [ -f "$LMX_MODELS/$MODEL/$d/model.safetensors" ]; then export LMX_DRAFTER="$d"; break; fi
  done
fi
exec "$HERE/engine/target/release/tierfall-engine" api --port "$PORT" --model "$MODEL" --variant "${VARIANT:-sc117-gsq-iq3_s}" ${CONTEXT_ARGS[@]+"${CONTEXT_ARGS[@]}"} --idle-mins 0 "$@"
