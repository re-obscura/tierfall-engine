#!/usr/bin/env bash
# Headless download of Qwen 4 35B-A3B uncensored (SC117 abliterated UD-Q4_K_M) + Turbo drafter.
set -u
ARIA="$(command -v aria2c || echo "$HOME/.local/bin/aria2c")"
MODELS="${LMX_MODELS:-$HOME/.local/share/LocalMaxxer/models}/qwen4-35b-a3b"
Q="$MODELS/sc117-ud-q4_k_m"
T="$MODELS/turbo"
mkdir -p "$Q" "$T"
BASE_Q="https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/f0341d188c5a9b7b1189705216afc071a94646c7"
BASE_T="https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
fetch() { # url dest sha
  local url="$1" dest="$2" sha="$3" dir base
  dir="$(dirname "$dest")"; base="$(basename "$dest")"
  if [ -f "$dest.sha-ok" ]; then echo "ok (done): $base"; return 0; fi
  if [ -f "$dest" ] && [ "$(sha256sum "$dest" 2>/dev/null | cut -d' ' -f1)" = "$sha" ]; then touch "$dest.sha-ok"; echo "ok (exists): $base"; return 0; fi
  echo "$(date +%T) start $base"
  rm -f "$dest" "$dest.aria2"
  "$ARIA" -x16 -s16 -k4M --file-allocation=none --allow-overwrite=true --auto-file-renaming=false \
      --max-tries=20 --retry-wait=3 --timeout=60 --console-log-level=warn --summary-interval=60 \
      -d "$dir" -o "$base" "$url" || { echo "FAIL $base"; return 1; }
  if echo "$sha  $dest" | sha256sum -c -; then touch "$dest.sha-ok"; echo "$(date +%T) done $base"; else echo "SHA MISMATCH $base"; return 1; fi
}
# turbo (already verified by earlier run; fetch skips if correct)
fetch "$BASE_T/model.safetensors" "$T/model.safetensors" 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d
fetch "$BASE_Q/UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf" "$Q/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf" 93808e18f16e4b34ed3a40d016f1eaa4464e520ccc4b247cba1d842d71137f4a
fetch "$BASE_Q/UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf" "$Q/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
echo ALL_DONE
