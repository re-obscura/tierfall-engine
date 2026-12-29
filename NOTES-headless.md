# LocalMaxxer headless fork — 4-bit Qwen 4, 512K context, OpenCode API

## Goal
- Headless `lmx-engine` only (no Electron app), OpenAI-compatible HTTP API for OpenCode with tools.
- Qwen 4 35B-A3B **4-bit uncensored** (SC117 abliterated UD-Q4_K_M), RTX 3070 8 GB target (now RTX 2060 6 GB for dev), monitor on iGPU.
- Context >= 512K tokens usable by agent.
- Speed target: 70+ tok/s agent on RTX 3070.

## Hardware (current dev box)
- Ryzen 7 5700G (8C/16T, AVX2), 30.7 GiB RAM (40.8 GB/s measured read), RTX 2060 6 GB
  (usable VRAM budget 4.86 GiB, 261.8 GB/s measured, PCIe H2D/D2H ~6.6 GB/s, Vulkan 1.4.357, driver 620.73.04).
- Disk: NVMe btrfs, ~67 GB free before model download.
- iGPU currently not exposed to Vulkan; must enable in BIOS + plug monitor into motherboard.

## Model (uncensored, from PR #60 knownBuilds)
- Repo: SC117/Qwen4-35B-A3B-abliterated-UD-GGUF, rev f0341d188c5a9b7b1189705216afc071a94646c7
- Variant: UD-Q4_K_M, 2 shards (23,664,328,800 + 11,520,258,240 = 35.18 GB)
  - 00001 sha256 93808e18f16e4b34ed3a40d016f1eaa4464e520ccc4b247cba1d842d71137f4a
  - 00002 sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
- Layout: `$LMX_MODELS/qwen4-35b-a3b/sc117-ud-q4_k_m/*.gguf`, turbo: `$LMX_MODELS/qwen4-35b-a3b/turbo/{config.json,model.safetensors}`
  (LMX_MODELS default `~/.local/share/LocalMaxxer/models`; turbo 790 MB from RadixArk/Qwen4-35B-A3B-Dflash2 rev 162f0a55...)

## Qwen 4 arch facts (from gguf inspect)
- arch `qwen4exp`, 40 blocks: 30 Gated DeltaNet (recurrent, constant state) + **10 QSA full-attention layers** (every 4th: 3,7,...,39).
- attention: head_count 16, kv_heads 2, key/value length 256, rope 64 dims; QSA indexer: 4 heads x 128, top_k 2048, compression 4.
- KV: 10 layers * 2 kvh * (256 + 16 scales) B * 2(K+V) = 1088 B/token/layer -> 10.88 KB/token Q8.
  - 512K KV = 5.70 GB (page-rounded, kv_pt≈1624 tokens/page at 4-bit pack -> 1.77 MB pages -> 3230 pages).
  - indexer kblk at 512K: 10 * (512K/4) * 128 * 2 B = 335 MB VRAM; isc 33.5 MB.
- LocalMaxxer catalog kv_kb_per_token=11.5, context_max on 8GB card per tuner ≈ 192K; on 2060 = 64K.

## Research: how others solved Qwen4 long context on small VRAM (llama.cpp, Dec 2026)
- Qwen4 QSA: only 10 full-attn layers, sparse top-k 2048; llama.cpp PR #34174 (merged 21.12.2026):
  `--kv-offload-dir` keeps sparse layers KV in mmap'd file (OS page cache), CPU gather selected rows; decode 5.00 -> 6.98 ms.
- PR #33774: zero-copy host-mapped sparse KV + gather selected rows into ~2 MiB VRAM scratch before flash attention
  (direct GQA reads of host memory are 7.6x slower over PCIe) — our chosen design.
- Discussion #34013: host-RAM KV + GPU LRU working set (VK_EXT_external_memory_host for Vulkan), 512K-1M on 2x2080Ti.
- BasinKV: indexer cache on GPU shrunk 8x; pinned host INT8 KV (INT8 >> INT4 for Qwen4, V has outliers); 4096-token GPU working set.
- SolemnLlama: q3_kv KV (4576 B/token) in system memory in place; 524K context works, 8/8 facts.
- SubQ Savant 1.4/1.5: closed API models with SSA (subquadratic sparse attention), no open weights/code -> ideas only
  (dynamic token selection; DeepSeek lightning indexer is O(n^2) in prefill, SSA linear). No reusable repo.

## Fork state
- Local clone `~/localmaxxer-fork`, branch `localmaxxer-headless` from jonathansigg PR #61 branch
  `claude/upstream-tool-calls` (contains PR #58 api mode + #61 tool calls, unmerged upstream).
- Also 1 edit from PR #60: `variant_at` reports unknown folder name as variant.
- Engine build: rustup + glslang 16.6.0 in `toolchain/`; `LMX_GLSLANG=$PWD/toolchain/glslang/bin/glslang cargo build --release`
  -> `engine/target/release/lmx-engine` (lmx-engine 0.3.0).

## Host-KV implementation (LMX_KV_HOST=1, default off)
- New shaders: `kv_gather.comp` (coalesced copy of selected K/V rows from page tables into VRAM scratch),
  `attn_dec_g.comp` (decode, split attention reading scratch), `attn_gqa_g.comp` (prefill subchunks reading scratch).
- gmodel.rs: host page allocator (64 MB chunks via `g.host_buffer` BDA host-visible coherent memory),
  ensure_kv writes host page addresses into kc/vc page tables, release_kv resets bump allocator,
  pieces()/pack()/unpack() adapted (saved starts keep working), split-attention race skipped in host mode.
  Scratch: ZT=8 tokens * 2052 keys * 2 kvh * 68 words * 4 B * 2 (K,V) = 17.9 MB VRAM.
- In host mode attention path replaced wholesale by `host_attn()`: subchunks of <= ZT tokens,
  per subchunk: kv_gather (grid sub x 129) -> barrier -> attn_dec_g+attn_comb (sub==1) or attn_gqa_g (sub>1) -> barrier.
- Guard: requires idx.is_some() (Qwen4 indexer), kv_q8, group<=8, hd<=512, no swa — i.e. Qwen4 only; others fall back.

## Commands
- Build: `cd ~/localmaxxer-fork/engine && PATH=$HOME/.cargo/bin:$PATH LMX_GLSLANG=$HOME/localmaxxer-fork/toolchain/glslang/bin/glslang cargo build --release`
- Download: `~/localmaxxer-fork/scripts-headless/download-model.sh` (aria2c 16 conn; log /tmp/opencode/dl.log)
- API: `LMX_MODELS=$HOME/.local/share/LocalMaxxer/models LMX_KV_HOST=1 engine/target/release/lmx-engine api --port 8787 --model qwen4-35b-a3b --context 524288 --idle-mins 0`

## Status / TODO
- [x] fork + engine build (API mode + tools)
- [x] host-KV shaders + Rust patch compiled (25 api unit tests pass)
- [x] model download + sha256 verified (SC117 UD-Q4_K_M uncensored, 2 shards + turbo)
- [x] inspect: 41 blocks in gguf (40 + 1 MTP stripped), 912 tensors; types Q8_0/Q5_K/Q6_K/IQ4_XS/Q4_K/IQ4_NL/BF16/F16/F32 — all supported
- [x] baseline PPL (no host KV, ctx 4096): ppl 9.6226, top-1 50.1%, 16.49 tok/s (2060, no turbo)
- [x] host-KV PPL (ctx 4096, same text 2165 tok): ppl 9.5883, top-1 50.0%, 18.58 tok/s — matches (sparse path + page crossing exercised)
- [x] prefill batched path (4472-tok prompt): coherent answer, 58 tok in 3.5s (16.6 tok/s)
- [x] 512K prealloc test (LMX_KV_PREALLOC=524288): 3230 host pages (~5.7 GB) allocated, generation works: VRAM 5.27 GB, 490 slots, budget 5.51 GB
- [x] API: /health, /v1/models, chat completions (SSE + non-stream usage), tool_calls OK (get_weather -> {"city":"Paris"})
- [x] prefix reuse across turns: req2 17.8 tok/s (206 tokens prompt reused), req3 13.1 tok/s
- [x] --variant <dir> added to api; run-api.sh default PORT=8789, variant sc117-ud-q4_k_m
- [x] OpenCode provider `localmaxxer` added to ~/.config/opencode/opencode.jsonc (baseURL 127.0.0.1:8789/v1, ctx 524288, tools)
- [ ] 3070: bench, turbo on, speed target 70+ agent (uncensored UD-Q4_K_M is heavier: experts avg ~5.1 bpw (down Q5_K/Q6_K 5.71, gate/up IQ4_XS/Q4_K/Q5_K 4.67), attn Q8_0/Q5_K 8.23 → 20.2 GB experts + ~3 GB body; slower than official Q4_K_M)
- [ ] if 3070 speed < 70: try SC117 UD-IQ4_XS (32.0 GB) or Abiray i1-Q4_K_M (36.0 GB) — knownBuilds in PR #60
- [ ] iGPU BIOS + monitor on motherboard when 3070 arrives

## Notes
- Ports 8787 (node limitesd.mjs) and 8788 (python3) are busy on this box -> use 8789.
- Freed before model tests (user approved): 80 leaked OpenCode MCP server procs (~2.5 GB), Chrome (~1.1 GB + 160 MB VRAM), Sunshine (restarted itself via launcher).
- 2060 6 GB: no room for Turbo drafter (mtp_extra ~1 GB), use LMX_NOTURBO=1; on 3070 leave Turbo on.
- API streaming holds short answers (HOLD=72 tokens) -> short replies arrive at the end; non-stream has usage.
- LMX_KV_PREALLOC is a test knob only (re-runs ensure_kv on every new session); do not use in production.
