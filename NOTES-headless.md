# LocalMaxxer headless fork — 4-bit Qwen 4, 512K context, OpenCode API

## Goal
- Headless `lmx-engine` only (no Electron app), OpenAI-compatible HTTP API for OpenCode with tools.
- Qwen 4 35B-A3B **4-bit uncensored** (SC117 abliterated UD-IQ4_XS), RTX 3070 8 GB target (now RTX 2060 6 GB for dev), monitor on iGPU.
- Context >= 512K tokens usable by agent.
- Speed target: 70+ tok/s agent on RTX 3070.

## Hardware (current dev box)
- Ryzen 7 5700G (8C/16T, AVX2), 30.7 GiB RAM (40.8 GB/s measured read), RTX 2060 6 GB
  (usable VRAM budget 4.86 GiB, 261.8 GB/s measured, PCIe H2D/D2H ~6.6 GB/s, Vulkan 1.4.357, driver 620.73.04).
- Disk: NVMe btrfs, ~67 GB free before model download.
- iGPU currently not exposed to Vulkan; must enable in BIOS + plug monitor into motherboard.

## Model (uncensored, from PR #60 knownBuilds)
- Repo: SC117/Qwen4-35B-A3B-abliterated-UD-GGUF, rev bcecd41730a26cb047d276ed1597d60eeeff0214
- Variant: **UD-IQ4_XS** (chosen for max resident experts in VRAM: body 2.46 GB vs 2.72 of Q3_K_XL -> ~835 vs ~735 slots on 2060; quality top-1 91.83/KLD 0.0532 vs 91.39/0.0569), 2 shards:
  - 00001: Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf, 20,516,282,464 B, sha256 7cfc30e5159a67346061c2084cf4e65f068b2b0ad17c12f255903767acdf317f
  - 00002: Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf, 11,520,258,240 B, sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
- Layout: `$LMX_MODELS/qwen4-35b-a3b/sc117-ud-iq4_xs/*.gguf`, turbo: `$LMX_MODELS/qwen4-35b-a3b/turbo/{config.json,model.safetensors}`
  (LMX_MODELS default `~/.local/share/LocalMaxxer/models`; turbo 790 MB from RadixArk/Qwen4-35B-A3B-Dflash2 rev 162f0a55...)
- Previous SC117 UD-Q4_K_M (35.18 GB, heavier dynamic ~5.1 bpw experts, 494 slots at 512k ctx on 2060) deleted.
- Quant scan (GGUF headers, uncensored SC117): IQ2_XS 24.52 total / experts 10.18 / body 2.32 / slot 0.99 MB;
  Q2_K_XL 27.68 / 13.27 / 2.39 / 1.30; IQ3_XXS 28.82 / 14.36 / 2.44 / 1.40; IQ3_S 29.89 / 15.52 / 2.35 / 1.52;
  Q3_K_XL 30.88 / 16.14 / 2.72 / 1.58; **IQ4_XS 32.04 / 17.45 / 2.46 / 1.70**; Q4_K_M 35.18 / 20.15 / 2.91 / 1.97;
  Q4_K_XL 36.62 / 21.39 / 3.10 / 2.09. All types supported by engine.
- Happ (VPN) turned off during download (paid traffic).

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
- [x] --variant <dir> added to api; run-api.sh default PORT=8789, variant sc117-ud-iq4_xs
- [x] swapped Q4_K_M -> UD-IQ4_XS (32.03 GB): same PPL text, ctx 4096, host-KV: ppl 9.4782 / top-1 50.5% (was 9.5883 / 50.0%), 821 slots (was 680), decode forward 53.6 ms (GPU wait 37.9, CPU experts 5.8, other 9.5), hit 69%, full 10240 experts warmed in RAM (10.5 s)
- [x] API ctx 524288 (margin 400): 608 slots (was 494), short-context 18.5-19.2 tok/s vs 17.8; tool_calls OK
- [x] API ctx 65536 (margin 200): 921 slots (+51%), but same ~18.0-18.4 tok/s -> not expert misses anymore, GPU wait dominates on 2060
- [x] OpenCode provider `localmaxxer` added to ~/.config/opencode/opencode.jsonc (baseURL 127.0.0.1:8789/v1, ctx 524288, tools)
- [x] Turbo on 2060: drafter loads (790 MB BF16 -> Q8 + 254 MB codebooks); engine reserves mtp_extra = 520 MB + state*7.
  At ctx 512k margin 400 -> only 12 slots; margin 200 -> 134 slots; ctx 64k margin 200 -> 324 slots.
  IMPORTANT: API sets params.no_tools=true; runtime disables drafter when no_tools (`has_df && !params.no_tools`),
  so plain chat (no tools in request) does NOT speculate. With tools (OpenCode always sends tools) client_params()
  sets no_tools=false and Turbo spec decode is active.
  Bench with 2 tools, temp 0, 2060 (tok/s): no-turbo 64k/m200 (920 slots): 15.5 new-short / 19.5 repeat / 17.5 long;
  turbo 64k/m200 (324 slots): 16.8 / 29.5 / 20.3; turbo 512k/m200 (134 slots): 22.2 / 29.6 / 20.2; tool-call warm ~1.5 s.
  Decision: keep 512K + Turbo + LMX_MARGIN_MB=200 (run-api.sh defaults), do not set LMX_NOTURBO.
- [ ] 3070: bench, turbo on, speed target 70+ agent. IQ4_XS: experts 17.45 GB (slot 1.70 MB, 587 slots/GB) + body 2.46 GB; on 8 GB expect ~1500-1600 slots at 512k, bandwidth x1.7, Turbo fits
- [ ] if 3070 speed < 70: try SC117 UD-IQ4_XS (32.0 GB) or Abiray i1-Q4_K_M (36.0 GB) — knownBuilds in PR #60
- [ ] iGPU BIOS + monitor on motherboard when 3070 arrives

## Implemented: max-speed Turbo stack (2026-12-29)
- `LMX_DVOCAB` now defaults to full target vocab (248320) instead of 65536 (`gmodel.rs attach_drafter`).
  CLI check 2060, code prompt: 6.30 -> 7.45 tokens/verify, draft 5.4 -> 8.8 ms.
- Drafter variants downloaded to `models/qwen4-35b-a3b/` (same 81 tensors/shapes, drop-in):
  `turbo-dari` (dari-ai/Qwen4-35B-A3B-DFlash2-Agent), `turbo-universal` (KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2),
  `turbo-inco` (incoai/Qwen4-35B-A3B-DFlash2); original RadixArk stays in `turbo`.
  `LMX_DRAFTER=<dir-name>` selects one; `run-api.sh` auto-picks `turbo-universal` -> `turbo-dari` -> `turbo`.
- API test (2060, ctx 524288, margin 200, tools, temp 0):
  | drafter | code tok/s | explain tok/s | agent tok/s | copy tok/s | tool tok/s | spec tokens/verify |
  | universal | 21.0 (240t) | 17.6 | 8.6 | 13.8 | 6.3 | 5.78 / 2.50 / 5.00 / 8.00 / 8.00 |
  | dari | 20.3 (228t) | 17.0 | 8.5 | 13.2 | 6.0 | 6.31 / 2.74 / 4.86 / 8.00 / 8.00 |
  | inco | 18.3 (242t) | 15.9 | 8.3 | 12.0 | 6.1 | 5.71 / 2.30 / 3.44 / 4.00 / 3.33 |
  | radixark (base) | 19.8 (243t) | 18.7 | 7.8 | 11.0 | 5.5 | 5.71 / 2.97 / 3.30 / 1.33 / 2.67 |
  Winner overall: turbo-universal (fastest tok/s in all 5 scenarios; dari close second; inco modest).
- VRAM reserve in `mtp_extra` lowered 520 -> 420 MB (measured drafter ~384 MB with full vocab).
  At budget 5.59 GB / 512k / margin 200: 196 slots (was 135); at budget ~5.48: 135 slots.
- `LMX_SPEC_STATS=1`: logs `spec stats: N verifies, T tokens (X/verify); copy ...` per API request.
- API tool-call copy-ahead: implemented opt-in `LMX_COPY=1` (api.rs sets copy_ahead when client tools present).
  Measured with universal: neutral/slightly slower (copy_call 6.55s vs 6.18s; tool 3.82s both) because DFlash2 already
  accepts 8/verify there; with base drafter it helped a lot (copy scenario 78 tokens from copy). Default = off.
- Final smoke (defaults, universal, 512k, m200): get_weather tool_call OK; write_file copy from prompt exact (91 tokens,
  6.5s, content 339 chars match); stream SSE OK; 35 GB disk free.

## Notes
- Ports 8787 (node limitesd.mjs) and 8788 (python3) are busy on this box -> use 8789.
- Freed before model tests (user approved): 80 leaked OpenCode MCP server procs (~2.5 GB), Chrome (~1.1 GB + 160 MB VRAM), Sunshine (restarted itself via launcher).
- 2060 6 GB: Turbo fits with LMX_MARGIN_MB=200 (134 slots at 512K); do not set LMX_NOTURBO.

## Turbo (DFlash2) research notes (2026-12-29)
- Drafter: RadixArk/Qwen4-35B-A3B-Dflash2, 395M params, 5 causal GQA layers (h=2048, 16q/2kv, hd=128, SWA 2048),
  taps of target layers [19,23,27,31,35], block 8 (anchor + 7 MASK), two-tap dynamic convs, candidate selector rank 256 / top-16
  with 2 codebooks [248320,256] BF16 (254 MB, read from host mmap, not VRAM). Engine load quantizes 2D weights to Q8 (~270 MB VRAM) + ring KV 42 MB.
  Engine reserve: mtp_extra = 520 MB + state_bytes*DF_CK(7) (~945 MB on Qwen4) = ~1.46 GB; this dominates VRAM cost on 2060, not the drafter.
- CLI acceptance on 2060 (LMX_TURBO=<turbo dir>, code prompt, greedy, ctx 4096, margin 200, 349 slots):
  LMX_DVOCAB=65536 (default): 6.30 tokens/verify over 20 drafts, draft 5.4 ms; LMX_DVOCAB=248320 (full target head):
  7.45 tokens/verify (hist 15/20 = all 7 drafts accepted), draft 8.8 ms. Default dv=65536 truncates draft output head to
  first 65536 of 248320 token ids -> loses ~18% acceptance; full vocab is a cheap win.
- Lossless: greedy exact via argmax verify; sampling uses rejection sampling (p/q ratio + residual) in runtime.rs spec_once -> output = target distribution.
- Drop-in better drafters for Qwen4 (same arch/tensors):
  - dari-ai/Qwen4-35B-A3B-DFlash2-Agent (agent/tool/code fine-tune; accepted/round over 7 drafts: agents 5.58 vs 3.41 published,
    tool calls 5.25 vs 3.20, edits 5.91 vs 5.79, code 4.44 vs 4.39, chat 2.79 vs 2.73).
  - KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2 (from Dari drafter, trained 43 min on 1x H100 ~ $2.89; +10.4% EAL_T8 T=1.0,
    +12.4% greedy over Dari; SpecForge recipe; Q4_0 fake-quant QAT).
  - incoai/Qwen4-35B-A3B-DFlash2 (long-context fine-tune of RadixArk).
  - GGUF quantized DFlash2 for Qwen4: gufo-org/Qwen4-35B-A3B-DFlash2-GGUF (BF16, Q4_K_M), ponzles (NVFP4/MXFP4), SuperLogic (Q4_0 sel4 pack).
- Research: DFlash (arXiv 2602.06036, ICML 2026, z-lab/dflash), DFlash2 (inco.ai blog 2026), SpecForge (sgl-project/SpecForge),
  tree drafting DDTree 2604.12989 / Bastion 2605.29727 / DForkTree 2611.12356 / Pando 2611.32269,
  semi-AR heads DSpark 2607.05147 / Wavefront 2611.31638 / DSpruce 2612.25909 / CPA 2611.31112,
  copy/grammar hybrids CoPyro 2611.27217 / DraftBridge 2612.23924 / Hybrid Spark 2611.05611 / Grammar-as-a-Drafter 2611.28349,
  DMTP 2611.37561 (native MTP first token + DFlash; Qwen4 MTP layer 40 = 0.594 GB in our GGUF, currently unused),
  smaller drafters NarrowSpec 2611.23835 (half/quarter hidden width), drafter quant OPQSpec 2612.16478 / ML-SpecQD 2503.13565 /
  Quantize the Target Quantize the Drafter 2607.04244, long context Far Not Just Long 2612.03576 / LEND 2612.45079 / DSparse 2612.45354 /
  DFly2 2611.34776 / LinearSpec 2612.02985, overlap HeadStart 2612.06227 / FuseSpec 2612.37709 / SoloSpec 2612.23239,
  training Draft-OPD 2605.29343 / SpecOPD 2611.02846 / AdaFlash 2607.19223 / BV Loss 2609.34832 / D-PAL 2610.28355.
- API streaming holds short answers (HOLD=72 tokens) -> short replies arrive at the end; non-stream has usage.
- LMX_KV_PREALLOC is a test knob only (re-runs ensure_kv on every new session); do not use in production.

## Kernel + VRAM tuning pass (2026-12-29, later)
- Build: glslang now runs with `-O` (build.rs); new `dec8r.glsl` register-friendly IQ4_XS/Q4_K/Q5_K/Q6_K/Q8/IQ1 decoder.
- Small-n MoE decode: `moen_gu.comp` (512 threads, 8-row WG, part-wise shared x) and `moen_down.comp` (256 threads, 16-row WG) rewritten.
  Bit-identical greedy output; verify pass 265.9 -> 163-168 ms (1.6x); `moen_gu` 2609.7 -> 828.2 us (3.15x), `moen_down` 1231.1 -> 441.5 us (2.8x).
- Prefill MoE: `moe_gu.comp` / `moe_down.comp` add a 32-token fast path for `pc <= 32` (thread row-pairs x warp token lanes,
  warp-uniform token guards, bank-conflict-free padded shared stride 65). Bit-identical outputs (`max|logits diff| = 0`).
  On 442-token prompt `moe_gu` 1068 -> 924 ms (13%); prefill is ~PCIe host-read bandwidth-bound (~5.2 GB/s for 4.8 GB streamed
  gate/up weights; 80 calls, 4085 items, 104032 pairs, avg 25.5 pairs/item; ~54% of pairs have pc <= 32).
- VRAM arena: `ARENA_CHUNK` 1 GB -> 64 MB + slot allocation capped by `vram_budget - margin - mtp_extra` in `GpuModel::load`.
  Kills chunk-slack overcommit (drafter could no longer allocate at ctx 4096/margin 200) and frees wasted arenas:
  - API 512K/margin200/IQ4_XS/Universal: slots **93 -> 423** (VRAM 4.84 GB / budget 5.41, drafter 384 MB).
  - CLI ctx 4096/margin200: slots 303 (drafter failed) -> 638 slots + drafter loads.
- API 5-scenario results after tuning (2060, 512K, margin200, IQ4_XS, Universal, temp 0, 3 tools):
  before: code 24.4, explain 20.9, agent 9.9, copy 16.7, tool 7.3 tok/s
  after:  code 27.0-28.6, explain 22.8-23.9, agent 9.7-10.5, copy 16.6-18.8, tool 9.8-10.2 tok/s.
  Smoke: get_weather tool_call OK, write_file exact 339-char copy OK, SSE stream OK; `cargo test --release` 52/52 pass.
- GSQ-RCO IQ3_S re-benchmark with new kernels (512K/margin200, 122 slots before arena fix; pre-arena-fix): code 25.8, explain 20.7,
  copy 17.7, tool 8.1 tok/s; PPL still worse than IQ4_XS (9.62 vs 9.48) and it is 3-bit -> **IQ4_XS stays default**
  (`VARIANT=sc117-gsq-iq3_s` opt-in).
- Experimental dense prefill int8 dp4a GEMM (`shaders/mm8.comp`, `gpu.rs`; initially `LMX_MM8=1`, superseded by two-pass below):
  64x64 tile, 128-k chunks, per-32 dynamic activation quantization via `q8rows`, padded shared layout.
  442-token prompt prefill 3.18 -> 2.47 s (~22%), dense `mm` 1.21 -> ~0.48 s (incl. quantize).
  ACCURACY CAVEAT: with clean reference (`LMX_EXACT=1 LMX_CBIAS=0`, 166-token prompt) KL vs FP32 is 0.089 (top1 kept);
  per-32 int8 activation quantization is too lossy to enable by default for 4-bit quality priority. Keep opt-in only;
  next step would be 2-pass residual quantization (q8 + q8 residual) or cooperative-matrix FP16.
- Accuracy/debug hooks found along the way: `LMX_DUMP_LOGITS=<path>` dumps prompt last-token logits; `LMX_EXACT=1` makes CPU
  expert kernels use exact FP32 dequant+dot (slow, for A/B). Without EXACT, CPU experts use Q8K (per-256) x quantization while
  GPU experts use FP32 x; mixing CPU/GPU experts (cache misses/streamed) changes routing and text for same prompt
  (KL seq vs batched 0.017 at 166 tok; 0.0002 with EXACT). Future quality item: align CPU expert activation precision with GPU.
- IQ4_XS codebook lookup in registers: `dec8rcb`/`dec9r` in dec8r.glsl load the 16-byte GKV table once per thread
  (`c0..c3`) instead of 8 global grid loads per weight; used in `moen_gu` and `moe_gu`. Bit-identical logits
  (`max|diff| = 0` on 166-token prompt). Clean decode profile (ctx 4096, 638 slots, 5 verify passes, 27 tokens):
  `moen_gu` 158.2 -> 140.7 ms, decode GPU busy 481.7 -> 462.5 ms, forward 28.3 -> 27.9 ms/token. GPU decode breakdown
  now: moen_gu+down 224 ms (48%), dense mvi/mvb kernels ~170 ms (37%), gdn/copy/q8rows/rmsnorm/etc ~70 ms.
  (LMX_PROF now drains profiler totals after prefill in LMX_TSPEC mode and prints a `prefill GPU busy` block.)
- Final API 5-scenario (2060, 512K/m200, 423 slots, IQ4_XS, Universal, greedy, 3 tools):
  code **30.1** tok/s (238 tok), explain **24.3** (350), copy **18.7** (91), tool 7.6-10.2 (output 25-36 tok),
  agent 9.4-10.5 (output 39-42 tok; prompt 442 tok prefill dominates). Baseline before this tuning pass: code 24.4,
  explain 20.9, copy 16.7. Smoke/get_weather/copy/stream and 52 tests pass.
- Dense decode int8 path: `mvi.glsl` now loads quantized x once per thread as two `uvec4` per token instead of eight scalar words;
  `q8rows` takes `x_stride`, so `mm_int8` accepts arbitrary x stride. `hc_up` (8192x256) no longer falls back to `mvb_q8`:
  `mvi_l8 8192x256` 8.7 ms / 405 calls vs `mvb_q8` 25.8 ms / 400 calls (extra q8rows +2.5 ms), net ~-15 ms.
  Output bit-identical on 27-token decode (`diff IDENT`). `mvi` grid cap knob `LMX_MVIG` (default 224; 48-96 slightly better
  before vectorization, after it 224 is fine).
- `moen_down` kind3 (Q4_K, cols<=512): hoist superblock header/scales and preload the 8 qs words per k-block once
  (`dec3_words`); 83 -> 80 ms decode. Tried same for `moen_gu` with preloaded IQ4_XS words or a 512-float shared codebook table:
  both were slower (register pressure / shared bank conflicts; 141 -> 165 ms) and reverted. 1024-thread/16-row `moen_gu` was
  neutral and reverted. Negative results kept here so we don't retry blindly.
- Clean decode profile after these edits (ctx 4096, 644 slots, 27 tokens, 5 verify passes):
  forward 27.9 -> **25.2 ms/token**, decode GPU busy 462.5 -> **392.7 ms**, generated 32.6 -> **37.2 tok/s**.
  Remaining decode GPU: `moen_gu+moen_down` 223 ms (57%; IQ4_XS/Q4_K weight decode bound), head 23 ms, qkv_gate 19 ms,
  ssm/attn_output 11 ms, hc 19 ms, q8rows 16 ms, copy 16 ms. Dense `mvi` matmuls are now VRAM-bandwidth bound
  (output head 508 MB/call -> ~217 GB/s; qkv_gate ~194 GB/s).
- Final API after dense-decode pass (2060, 512K/m200, 429 slots, IQ4_XS, Universal):
  code **29.8** (228 tok), explain **25.6** (350), agent **10.6** (42), copy **19.8** (103), tool 7.8 (25 tok).
  `cargo test --release` 52/52 pass.
- `q8rows` vectorized (8 `vec4` loads, `pack4`, 32-thread WG): 16.1 -> 7.1 ms per 2585 calls decode; output identical.
  Decode profile now: GPU busy 386.8 ms / 27 tokens, forward 25.0 ms/token, generated 37.5 tok/s (ctx 4096, 644 slots).

- Dense prefill `mm8` upgraded to **two-pass residual int8**: `q8rows2.comp` writes `x ~= d1*q1 + d2*q2` per 32-block,
  `mm8.comp` does both dp4a products against shared q8 weights (64x64 tile, 128-k chunks). Accuracy vs FP32 reference
  (`LMX_EXACT=1 LMX_CBIAS=0`, 166-token prompt): KL **0.0047** / rms 0.42 (single-pass was KL 0.089 / rms 1.13; top-1 kept),
  i.e. now below the engine's existing CPU/GPU expert mismatch (KL 0.0167). 442-token prompt prefill **3.32 -> 2.69 s** (~19%).
  **Enabled by default** (`LMX_NOMM8=1` or `LMX_MM8=0` to disable; opt-out stays bit-identical to old path).
  API 5-scenario with mm8 (2060, 512K/m200, 429 slots): code **31.3**, explain **28.8**, agent **12.4**, copy **22.6**,
  tool **12.4** tok/s (agent output 42 tok vs 9.4-10.6 before; copy 91 tok).
- **Big decode win: disable host-BAR GPU expert streaming (`LMX_STREAM=0`, now default).**
  Heavy GPU cache misses (`list.len() >= 3`) were copied into `Mem::Upload` host memory and read by GPU shaders over PCIe
  (~5 GB/s); 2140/12800 pairs (21.7%) were streamed in the 27-token 512K/m200 run. GPU kernel time was therefore dominated
  by PCIe latency in `moen_gu`/`moen_down`: stream=48 GPU busy **383 ms**, `moen_gu` **139 ms**, `moen_down` **79 ms**;
  stream=0 GPU busy **293 ms**, `moen_gu` **62 ms**, `moen_down` **31 ms**; CPU experts 4.7 -> 7.2 ms/token (overlapped).
  `LMX_STREAM=0` API (2060, 512K/m200, 430 slots, IQ4_XS, Universal):
  code **38.6** (was 29.1), explain **33.1** (28.3), agent **15.7** (12.4), copy **30.5** (19.2), tool **18.0** (8.4) tok/s
  in the paired run; default rerun: code 42.0, explain 31.5, agent 15.2, copy 24.9, tool 14.1 (short outputs vary).
  `LMX_STREAM=N` (N>0) re-enables the old host streaming path; smoke PASS, `cargo test --release` 52/52.
  Caveat: previous streamed heavy misses are now computed by CPU experts (Q8K per-256) instead of GPU FP32, so outputs can
  differ slightly from the streaming path; this is the same pre-existing CPU/GPU expert precision mismatch recorded above.
- Kernel-shader occupancy probe (`VK_KHR_pipeline_executable_properties` stats via a temporary dev tool):
  `moen_gu` generic = 64 regs / 226 KB binary -> 2x512-thread WGs/SM (full occupancy), fastest.
  K9-only specialization = 81 regs / 39 KB -> 1 WG/SM, slower (139 -> 151 ms); hoisted K9 = 83 regs / 170 ms;
  WS codebook table = 64 regs / 33 KB / 141 ms; WG256/384 = 80 regs / 140-144 ms; sequential gate/up = 83 regs / 164 ms.
  Kept generic `moen_gu`. `moen_down_k3` (kind3 compile-time specialization) = 64 regs, binary 106 -> 16 KB, ~0.5-1 ms
  win per 27 tokens, output bit-identical; kept.
- **Headless API prefix cache for the fixed tools/STYLE header (big TTFT/tool win).**
  `runtime::generate` only passed a cached base for plain prompts; tool requests re-prefilled the whole ~340-token tools schema +
  STYLE system message on every request. Now it builds a base prompt from the tools/effort header + our inserted STYLE system
  message and passes its token length to `turn_once`, which prefills it once, snapshots via `mark_base` and restores it for
  later requests (`prepare` -> `restore_base`) while still reusing longer live/snap conversation prefixes when available.
  Cold prefill with tools (phase script, max_tokens=1): code 1.79 -> 0.42 s, explain 1.56 -> 0.41, agent 2.01 -> 0.59,
  copy 2.00 -> 0.56, tool 1.42 -> 0.37 s. API 5-scenario (prof_api, default 512K/m200): code 42.0 -> 51.9 tok/s,
  agent 15.2 -> 27.0, copy 24.9 -> 46.2, tool 14.1 -> 29.8; explain 31.5 -> 31.0 (decode-dominated, noise).
  Smoke (tool_call, exact 339-char write_file, SSE) PASS; tests 52/52.
- **CPU expert multi-token batching**: `dot_k_multi` now processes 8 tokens per weight decode and tails 5-7 in one pass
  (previously repeated 4-token passes, re-decoding weights). CPU expert bench (`LMX_EXPBENCH=13x20 LMX_EXPBENCH_K=13`)
  3.30 -> 2.75 ms/layer (~20%); k=6 0.94 ms for 14 experts. Decode k=1-2 is memory-bound and unchanged. Dev knobs:
  `LMX_EXPBENCH_K`, `LMX_DECSTATS`, `LMX_LATE_SHARE`, `LMX_LATE_CAP`, `LMX_LAG`, `LMX_SWAPMOST`, `LMX_SHARE` (defaults unchanged).
- **Batched state copies + transfer-command tables + top-k routing.**
  - `copy_plan.comp` copies all 71 snapshot/guard/trail states in one dispatch (mode 0..8) instead of 71 `vkCmdCopyBuffer`
    calls per rollback/snapshot/restore; CLI ZS output IDENT, decode `copy` time 14.1 -> 8.6 ms (856 -> 456 calls) per 27 tokens.
  - `moe_batch` / `experts_gpu` / `moe_single` now send routing tables and CPU-expert outputs with `vkCmdUpdateBuffer`
    (`update_u32` / `update_bytes`) instead of writing host BAR buffers and copying them to VRAM; output IDENT (CLI ZS & no-ZS),
    removes ~400 tiny copies and the 90 KB meta copy per layer-half on prefill.
  - `Model::route_biased` selects top-k with an insertion top-k over exact (score desc, index asc) order instead of sorting all
    256 experts with Vec allocations; bit-identical selection/weights, unit test `top_k_matches_full_sort`.
  API phase (512K/m200): code 51.9 -> 60.7 tok/s, explain 41.6 -> 46.4, agent 30.1 -> 33.3, copy 46.2 -> 51.0; smoke PASS;
  tests 53/53.
- **Short-batch and narrow-row mm8 tiles + q8 activation reuse cache.**
  - `mm8s.comp` (R=16×T=64) for narrow matrices (rows<=1024); `mm8t.comp` (R=64×T=32) and `mm8s32.comp` (R=16×T=32)
    for short prefill suffixes (<=32 tokens). Measured suffix lengths after the 338-token tools/STYLE base: code 23,
    explain 28, tool 23, copy 77, agent 90. Same per-output accumulation order as `mm8` -> CLI outputs IDENT.
    Dispatch: `LMX_MM8S=1|0|old` overrides, default auto (small rows <=1024; short n<=32).
  - `mm_int8`/`mm8` reuse the last x quantization when consecutive matmuls use the same x vector (q/k/v, gate/up, shared
    expert, drafter q/k/v and gate/up). CLI 27-token decode: `q8rows` 2543 -> 1729 calls, prefill `q8rows2` 766 -> 478,
    output IDENT, GPU busy 248 -> 246 ms. Off: `LMX_NOQ8C=1`. `LMX_MM8X=1` opt-in relaxes x_stride==cols for mm8
    (hc up); default keeps old FP32 `mm` path (prefill wall neutral).
  - API 5-scenario (`prof_api`, 512K/m200): code 57.6, explain 43.6, agent 32.8, copy 52.3, tool 40.1 tok/s.
    CLI decode 56.1 tok/s (forward 16.5 ms/token). Smoke PASS; tests 53/53.
  - Sweeps: more expert slots (454->664 via CTX=16384) only +1% hit rate, not worth freeing kblk; LMX_NOPIPE slower
    (0.63 vs 0.55 s agent prefill); LMX_CBIAS/LMX_CPROT/T=8 threads no consistent win.
- **CPU expert scheduling tweaks + verify fast path.**
  - `experts_batch`: groups sorted by token-list length descending (heavy groups first, better tail balance; `LMX_NOSORT`
    reverts) and down-projection chunk size configurable via `LMX_DCHUNK` (default 128; 64/128 equal in `prefbench`).
  - ZS verify fast path copies `ms` rows out of the mapped landing buffer with `memcpy` instead of per-float `from_bits`;
    CLI 27-token decode 56.1 -> 61.7-62.5 tok/s, output IDENT.
  - `LMX_DFK` knob (default 7) for drafter verify chunk; 2/3/5/7 sweeps no win over 7. Prefetch attempt in
    `dot_iq4xs_n`/`dot_q4k_q8k_n` regressed (memory-bound kernels already saturate); reverted.
  - `LMX_THREADS=12/16`, `LMX_CBIAS`, `LMX_CPROT=3` no consistent win. `CTX=16384` API check clean (no HTTP 500
    reproduced): code 64-68, explain 37-40, agent 33-34, copy 52-53, tool 34 tok/s.
  - Smoke PASS; tests 53/53.
- **ZS sync path investigation (negative, important).**
  - `wait2` polls the host-mailbox flag with volatile/coherent BDA loads. On this RTX 2060 + NVIDIA 620.73.04 Linux
    setup, shader polls never observe CPU writes to host-visible mailbox memory (GPU caches the sysmem line; observed
    stale word until a fresh load after loop end, independent of seq/restart). Every ZS step therefore burns its poll
    budget and dooms; `zs_recover` sets `cool=8`, so API/CLI decode spends ~8/9 of verify passes on the non-ZS
    (`forward_layers` sync) path. The earlier profile `copy` 11382 calls were non-ZS `layer_readout` copies.
  - Moving the mailbox to `DEVICE_LOCAL|HOST_VISIBLE` (BAR VRAM) and polling with `atomicAdd(word, 0u)` fixes
    visibility (0 redos, all 40 layers served per verify), but CPU reads/writes of the mailbox then go over BAR/PCIe and
    `serve_zs` per-layer loop overhead explodes (`other` 2.8 -> 14.7 ms/token): ZS path ~31 tok/s vs non-ZS ~40 tok/s
    on explain. So the non-ZS sync path is the effective fast path on this machine; do not sink time into fixing ZS
    unless a fast host coherent mailbox becomes available. All ZS debug shader/Rust edits reverted.
- `Push` switched from `Vec<u8>` to a 128-byte inline stack buffer (no heap alloc per GPU dispatch, ~140k/request).
  Smoke PASS, tests 53/53.
- **Hot-path cold-expert prefetch bug (big CLI win).**
  - `moe_batch` ran `madvise(MADV_WILLNEED)` on every missed expert on every layer while `cold > 0`; initial
    `cold = 400` meant the first 400 layer calls kept that path active even after the RAM warm-up had all experts in
    page cache. Measured via phase timers: `build` (table/group construction + prefetch) was 2.38 ms/token in CLI
    decode (n=6.75 verify), forward 14.8 ms/token, 62.8 tok/s.
  - Set initial `cold = 0`; `mark_cold` now arms a short `cold = 16` window only if a layer is genuinely slow
    (`dt > 0.4 ms/expert`; warm is ~0.06 ms/expert, cold NVMe page-fault is ~0.5+ ms/expert).
  - CLI 27-token greedy (`LMX_TSPEC=1`, 512K/m200, universal): **62.8 -> 71.5-74.4 tok/s**, output IDENT,
    `build` 2.39 -> 0.02 ms/token, forward 14.8 -> ~11.7 ms/token. `prefbench` agent cold suffix 0.551 -> 0.534 s
    median. Smoke PASS; tests 53/53.
- **Reasoning effort / thinking in the OpenAI API (and OpenCode).**
  - `src/api.rs` previously hard-coded `Effort::Off` and dropped `reasoning_effort`, and `Reply` discarded `think` token events. OpenCode therefore never saw thinking blocks and its effort variants were decorative.
  - The API now maps `reasoning_effort` (`off/none`, `low/minimal`, `medium/high/default`, `xhigh/max`) onto Qwen4 `Effort`, streams engine thinking tokens as `reasoning_content` SSE deltas (and includes it in non-stream messages), and restores `reasoning_content`/`reasoning` from prior assistant history into the Qwen4 prompt.
  - OpenCode config (`~/.config/opencode/opencode.jsonc`) declares `capabilities.reasoning.effort = ["off","low","high","xhigh"]`, `compatibility.reasoningField = "reasoning_content"`, and `settings.reasoningEffort = "high"`. Default when no effort is sent remains `off`.
  - Tests 56/56. Verified via curl: `reasoning_effort=low` returns thinking in `reasoning_content` and answer in `content`; engine log reports `effort low`.

- **Live telemetry endpoint `/stats` (`src/telemetry.rs`, API route `/stats` and `/v1/stats`).**
  - Engine now publishes live request phase (`loading/prefill/decode/idle`), prefill progress, decode tok/s, thinking flag, speculative verification ratio, TTFT, last-request summary (tokens, speed, prompt/reused cache, expert-cache hit rate/swaps/slots), engine VRAM used/budget, and GPU telemetry (nvidia-smi sampled every 2 s: temp, util, VRAM, power, fan) plus host RAM.
  - Runtime hooks update telemetry from `turn_once`/`Out::push`; `generate` finalizes `last`. `/stats` never takes the GPU lock, so it answers instantly during generation.
  - OpenCode bottom strip (`~/.config/opencode/plugins/polza-status`): Z.AI block removed from the strip; new `ЛОКАЛЬНАЯ` block polls the plugin RPC `local` (server fetches `http://127.0.0.1:8789/stats` every second) and shows live tok/s, prefill progress bar, engine VRAM meter, GPU temperature/util meter, with full details in the tooltip. Plugin GUI and server typecheck pass; RPC method `local` verified via `/api/rpc/polza-status/local`.

- **Model load/unload without stopping the server (`POST /v1/model/load`, `/v1/model/unload`).**
  - `unload` waits for the single request slot (returns 409 `the engine is busy with another request` if a generation is active), takes `State.model` via `crate::unload`, frees GPU/CPU memory (~5.3 GB VRAM released in ~0.9 s), keeps the HTTP server and telemetry alive; `set_unloaded` keeps the last model/variant/context and zeroes VRAM/slots.
  - `load` claims the request slot, marks telemetry `loading`, spawns a `lmx-model-load` thread that calls `crate::load` with the server's model/variant/context (falling back to telemetry's last values) and releases the slot when done; returns immediately (`{"ok":true,"loading":true}`). Next chat request waits on the slot until loading finishes.
  - OpenCode strip: `ЛОКАЛЬНАЯ` now has a compact outlined button `Загрузить` / `Выгрузить` (disabled while prefilling/decoding/loading; shows `Загрузка…` while loading); it calls plugin RPC `localModel -> POST /v1/model/{action}`. Busy/error text is shown in the tooltip.
  - Verified: direct unload frees GPU mem 5743 -> 705 MiB and reload restores 5743 MiB; plugin RPC `localModel` load works; unload during decode returns HTTP 409 and does not disturb the answer.
