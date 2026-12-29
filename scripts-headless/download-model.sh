#!/usr/bin/env bash
# Qwen 4 35B-A3B uncensored (SC117 abliterated UD-IQ4_XS) + Turbo drafter.
set -u
ARIA="$(command -v aria2c || echo "$HOME/.local/bin/aria2c")"
MODELS="${LMX_MODELS:-$HOME/.local/share/LocalMaxxer/models}/qwen4-35b-a3b"
Q="$MODELS/sc117-ud-iq4_xs"
T="$MODELS/turbo"
mkdir -p "$Q" "$T"
REV="bcecd41730a26cb047d276ed1597d60eeeff0214"
BASE_Q="https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/$REV"
fetch() {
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
fetch "$BASE_Q/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf" "$Q/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf" 7cfc30e5159a67346061c2084cf4e65f068b2b0ad17c12f255903767acdf317f
fetch "$BASE_Q/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf" "$Q/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
echo ALL_DONE
