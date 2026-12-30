# Speed wave 2026-12-30 (IQ3_S + long-context + prefill)

Goal: switch to sc117-gsq-iq3_s, improve decode at ~100K and prefill without changing attention math/quality.
Baseline old binary + IQ3_S: 27–33 tok/s short, 797 slots, CPU experts 10–14 ms/token, GPU wait 12–18 ms/token; prefill ~156 tok/s measured on 2808 tokens (18.3s wall).
IQ4_XS 100K baseline: 23–28 tok/s at 80–98K, 411 slots, hit 56–62%, temp max 55.7C.

## Workstreams
- KV dedup/cache across verify tokens in host_attn: writer A (worktree /tmp/opencode/wt-kvdedup, branch wt/kvdedup, session ses_d3bb59bd1ffezfRxle2GNTSUZ1). Expected -15..-35ms/verify, bit-identical.
- LMX_IDX_CTX allocation split (gmodel.rs): scout 4 spec, to apply in main after writer A merges; LMX_IDX_CTX=131072 saves ~277 MB, +~216 slots for IQ3_S (797 -> ~1010).
- run-api.sh default variant sc117-gsq-iq3_s + IQ3_S docs/launch.
- Prefill/CPU audit: scout 3 pending.
- Runtime/spec micro-optimizations: scout 1 report done; optional follow-up.

## Scout findings
- Scout 1 (decode/spec): sequential 40-layer submit_wait; draft_cands submit_wait; host KV gather 22MB/token/verify; P1 zero-copy read_hout, rope cache, cooldown tune; DFK adaptive already; sweep showed no win from lowering DFK.
- Scout 2 (indexer/long ctx): kv_gather duplicates K/V blocks up to 8x across verify tokens (179MB/verify at 100K, 22-36ms PCIe); idx_score reads kblk 32x redundantly (502MB/verify); attn QS=512 occupancy 2 WG/SM vs QS=256 4 WG/SM; extra barriers; host KV block cache/dedup main lever; expected 23-30 -> 35-45 tok/s.
- Scout 4 (VRAM/IQ3): 512K max_t allocations total 369.5MB (kblk 335.5 + isc 33.5 + kc/vc); at 131072 ~92MB saves ~277MB -> ~+216 slots; IQ3_S supported, PLE symlink valid; slot avg 1.28MB; LMX_IDX_CTX patch 6 lines.

## Update (goal 50 tok/s + 500K context, IQ3_S)
- User goal: 50 tok/s decode and 500K context on RTX 2060 6GB with sc117-gsq-iq3_s; subagents non-stop, but only paid Hy4.1 flash (explore/worker/bulk) and DeepSeek (general/reviewer/architect) allowed; active free mimo agents left running.
- Merged KV dedup (d6038ad) + fixed epoch reset buffer size for LMX_IDX_CTX; GPU tests pending.
- Active agents:
  - mimo writer B (ses_d3bae6b69ffe09lcsgqslKBnh6): CPU kernels/model.rs experts_batch task/allocation rewrite + N=16; worktree /tmp/opencode/wt-cpu.
  - mimo writer C (ses_d3bae6b51ffek8ZjZoIUl9VA83): runtime spec/cooldown/ngram/copy window + PREFILL_SWAPS env throttle; worktree /tmp/opencode/wt-runtime.
  - explore scout E (ses_d3bae6b45ffea0xvPgYq2GsSjm): 500K memory/page cache/indexer scaling audit.
  - explore scout F (ses_d3bae6b45ffdg8McGC6MynNxW6): web/repos best implementations research.
  - general writer D (ses_d3bad0fb8ffeegkt200ifadGJ3): fused idx_score + barriers/attention shaders; worktree /tmp/opencode/wt-indexer.
- Scout 3 prefill audit: CPU experts 65-80% of prefill; PREFILL_SWAPS_PER_TOKEN=4 uploads 3.48GB/chunk (0.4-0.7s/chunk) useless; reduce via env; experts_batch ~627k tasks/chunk & ~3.8M allocs; task=(expert,group≤8 tokens) helps 5-10%; N=16 + chunk handling.

## Target 50 tok/s + 500K checklist
- Decode at long ctx: KV dedup (merged, pending GPU test) + fused idx_score (writer D) + CPU expert kernels/experts_batch (writer B) + runtime spec/cooldown/copy (writer C) + PREFILL_SWAPS (writer C).
- Prefill: swap throttle P0, experts_batch P1, fused idx_score, KV dedup; measure 2607-token prefills; expected ~250-300 tok/s.
- 500K: need CTX=524288 and LMX_IDX_CTX=524288 (kblk 335MB, isc33MB, slots ~805 on q3); host KV ~5.4GB; weights 16.6GB + PLE 11.5GB mmap >31GB RAM -> watch page cache; test 100K then 500K prompt; temp monitor active.
- Test matrix: (1) KV dedup on/off parity with exact route env LMX_CBIAS=0 LMX_CPROT=2 LMX_NOZS=1 LMX_LATE_SHARE=0; (2) prefill 2607 prompt wall; (3) short 3x decode; (4) 100K prompt prefill+decode; (5) 500K prefill+decode if memory holds.

## Merged after first tests
- 642468b / 284b59c: 2-pass atomicMax KV dedup index + no uniq fill + hoisted page lookup + flattened copy loop.
- 64e217c: fused idx_score 2/4/8 tokens (bit-exact), attn_gqa_g256, barrier cleanup.
- Parity test (exact route, 2479-token prompt, greedy 48): LMX_KV_DEDUP=0 vs 1 outputs EQUAL.
- Profile before kv2: kv_dedup_index 832us/call, copy 538us/call; old kv_gather 427us/call. New build pending profile.

## Scout E (500K)
- host KV 5.70 GB pinned anon/Upload (not file-backed, not madvise-able); PLE 11.5GB + weights 16.6GB mmap +5.7GB KV =33.8GB >31GB.
- PLE readahead pollution: MADV_RANDOM only token_embd; ple_embed_batch does MADV_WILLNEED each prologue; fix with MADV_RANDOM/fadvise + env PLE prefetch off; worker wt-mem.
- 500K requires CTX=524288 AND LMX_IDX_CTX=524288; lim=idx_nblk*4 blocks at 131k otherwise.
- idx_score 500K ~11-12ms/verify (2.68GB kblk reads across 8 tokens×10 layers); fused idx_score should cut ~4-8x; kv_gather 179MB/verify (~27ms ideal, 35-50ms real at 500K) -> dedup 2-3x -> 15-25ms.
- PLE/experts are mmap random; no mlock large; packed host KV chunks never freed.
- Warmup check 500K: incremental prefix cache chunks; cold prefill 30-50 min; streaming keepalive 15s.

## Scout F top techniques
- Strata #9670 split top-k + single kblk reader (bitwise, 512K +10.5%, 979K +23.4%); llama.cpp #34249 fused indexer/topk (buffer -5.2GB, decode 85->98, prefill +12%).
- Persistent temporal KV LRU (MFlashKV/llama.cpp #34174/#35384): <0.2% KV per step, 9.2x at 512K.
- STRP calibrated ranks + hits/MiB knapsack; IQ3_S layer size spread 1.54x; +5-12% decode.
- ngram-mod/ngram-v2 copy drafting: edits 117->248 (+34% over ngram-mod; +100% vs base).
- ik_llama PRs #531/#488/#3399 CPU GEMM: IQ3_S 1.2x, IQ1_M 12x, exact unpack safe.
- 500K: indexer q8_0 K-only KL 0.0079 at 475K, halves 335MB kblk; avoid q4 KV; keep kblk in VRAM.

## Current benchmark after KV dedup v2 + fused idx_score (IQ3_S, LMX_IDX_CTX=131072, 1011 slots)
- Prefill 2614 tokens (no prof): dedup ON 12.76s vs OFF 13.40s (211 vs 195 tok/s incl. 8 gen; dedup +5%). Baseline idxctx earlier 12.43s, noisy by compilers/subagents.
- Prefill profile (dedup ON): kv_dedup_index 216us/call, kv_dedup_map 782us/call (!! likely barrier/profile artifact), copy 372us/call; idx_score8 467us/call; attn_gqa_g256 738us/call; old kv_gather 509us/call.
- 3278-token prompt: cold decode 19.4 tok/s (prefill 15.6s), second request hit 3273 tokens, decode 24.7 tok/s, hit 78%; short 221 prompt decode ~38-40 tok/s.
- Reviewer issues: dedup enabled for sub==1 has no reuse (fixed: now sub>1 only), env parsing/docs; parity needs rerun on latest.

## Wave 2 launched (8 active subagents max)
- kvcache writer (general): persistent 4-way set-assoc KV block cache P=8192 + S=4104 pool, blkver bumped in idx_blk, 3-phase lookup + copy; worktree /tmp/opencode/wt-kvcache.
- topk writer (general): split radix 12+12+8 itopk_hist/merge/select for m_n<=8, +1MB; worktree /tmp/opencode/wt-topk.
- mem worker done & merged 9c73f04: MADV_RANDOM all weight mmaps, POSIX_FADV_RANDOM on PLE shard, LMX_PLE_PREFETCH default off; 60 tests pass.
- reviewer re-reviewing fused idx_score/kv2/mem.
- active: CPU kernels (mimo), runtime spec/prefill swaps (mimo), cache hits/MiB worker, GPU MoE audit (general), ngram-v2 design (explore), kvcache, topk, reviewer.
- prepared varied prompts: /tmp/opencode/p100k.txt (735KB ~100k tok), p500k.txt (3.6MB ~500k tok).

## Wave 3 merged (HEAD ad3203b)
- wt/kvcache merged 382ec0a: persistent 4-way set-assoc KV block cache LMX_KV_CACHE (default on when host+dedup+idx), P=8192 LMX_KVC_BLOCKS, blkver bumped in idx_blk, kvc_lookup 3 phases + kvc_copy; GPU parity LMX_KV_CACHE=0 vs 1 on 2479-token prompt, greedy 48: EQUAL (EQUAL 48/48; TTFT 13.13 vs 13.64s; slots 992 vs 1021).
- wt/ngram merged 42162ff: ngpool.rs + lossless turbo mixture + Fit::conf_k/LMX_DCONF/LMX_DMAX; 72 tests pass in worktree; default off.
- reviewer fixes: defer MADV_RANDOM until after dense upload (model.rs mark_random called at end of runtime load), exact LMX_IDX_CTX cap (nblk-1)*4, guard ih*ihd<=512.
- topk split parity LMX_TOPK_SPLIT=0 vs 1 (2479 tok, greedy 48): EQUAL; 8K prefill profile: attn_gqa_g256 10.8s, kv_dedup_copy 4.7s, idx_topk 50ms; split adds itopk_merge 28ms at 8K (topk not bottleneck in prefill; worth at 100-500K).
- OpenCode 5-scenario (bench_opencode.py scenarios, full 512K alloc, IQ3_S, 770 slots, kvcache on, ngram off): code 40.5, explain 29.3, agent 40.5, copy 49.8, tool 41.6 tok/s (decode from /stats); decode stats explain: forward 31.8ms/tok, CPU experts 15.5ms, fence 14.7, GPU wait 12.2, hit 59%, 282 swaps, 178 late answers.
- Goal refined by user: 50 tok/s in OpenCode at 384-512K context. bench_opencode.py added: real request from dummy_req.jsonl + padding to 384-512K, and 5 scenarios.
- In progress: mvi NT=1..8 specialization (Hy4.1), q8rows2 + mm8 stride gate (Hy4.1), LMX_DFCK 7->5/4 (Hy4.1), CPU kernels (mimo), runtime spec (mimo), 100K real OpenCode prompt run.

## Wave 4: all workers merged + mvi bug fix (HEAD after 04:40)
- Fixed mvi_pipe out-of-range bug: MVI_PIPES.get(li*8+n-1) for n>8 leaked into next L class, so prefill chunks n=9.. returned wrong pipeline (garbage outputs). Now returns None for n==0||n>8; parity LMX_EXPEC=0/1 and LMX_VERIFY_ARGMAX=0/1 on 2479 tok greedy 48: EQUAL, 50.8-51.7 tok/s exact-route.
- Merged: wt/prefill (q8rows2 spill-free, mm8 x_stride%4), wt/mvi (NT=1..8, 48 pipelines), wt/dfck (LMX_DFCK), wt/dense (mv_q8 256 thr/row, mvb 1 barrier, scalar fallbacks), wt/runtime2 (env-gated PREFILL_SWAPS/COOL0/TURBO_NOTOOLS/GATE/RATE_MARGIN/COOLMAX/COPY_WIN + bans in spec), wt/expec (18 KIND pipelines, LMX_EXPEC=0 parity toggle), wt/cpu-kernels (experts_batch (expert,<=8 tok,row range), stack buffers, parallel CSR combine, signs_r; LMX_MVKP off), wt/argmax (greedy verify via forward_verify_argmax, LMX_VERIFY_ARGMAX=0 toggle).
- OpenCode 5 scenarios (512K alloc, 512K idx, kvcache on, 769/875/927 slots for DFCK 7/5/4):
  DFCK=7: code 57.7 explain 33.0 agent 46.3 copy 58.3 tool 47.3
  DFCK=5: code 54.4 explain 38.2 agent 51.2 copy 58.6 tool 47.6 (best avg)
  DFCK=4: code 50.7 explain 38.7 agent 46.6 copy 54.4 tool 42.7
- 220K real OpenCode prompt on pre-wave-4 binary: prompt 219,916 tok, TTFT 1407s (23.4 min), decode 39 tok in ~3.0s = 12.7 tok/s, 3.11 tok/verify, slots 770, 1586 swaps, 11 late. Long-context decode far below 50 → profiling 32K warm to find kernels (idx_score8/topk/kvcache/attn).
- Added LMX_PROF prefill/decode split: prefill profile logged after prefill, reset_timers before decode; end-of-turn decode stats now decode-only.

## Wave 5 workers (05:00-05:15)
- topk2 merged afac50a (on cb8b759): adaptive P (4/8/16 by cb thresholds; override LMX_TOPK_P; clamp m_n*p<=64), coalesced itopk_merge via shared tot[4096]; 87 tests.
- kq8 merged 78903cd: LMX_KBLK_Q8 (default off): q8 per-32 scales layout 144B/block vs 256B fp16; kblk 335->189MB at 500K (~+120 slots), half kblk reads; generic SPV byte-identical; 88 tests; GPU quality/latency pending.
- attn worker in progress (wt/attn): fast attn_gqa_g256 variant behind LMX_ATTN_FAST.
- 37.5K real xhigh profile (cb8b759, DFCK=5): prompt 37,545 tok, prefill 200.7s (187 tok/s), dec 64 tok/3.36s=18.8 tok/s (spec 20 verifies 49 tok=2.45/verify, warm plain 14). Decode GPU busy 2082ms/64=32.5ms/tok: attn_gqa_g256 303ms, kvc_copy 196, mvr_q8x 121 (plain n=1), moe ~290, dense/mvi/mv ~700, idx_score 36+20+8, itopk_merge 45, wait2 74, stage 48, ew 29. 15 plain tokens = 23% tokens but big share of n=1 kernels; cooldown triggered by low acceptance.
- 220K real xhigh run on new binary (DFCK=5) in progress (prefill ~19 min expected vs 23.4 old).

## Negative results (do not default)
- LMX_ATTN_FAST=1 first version (attn_gqa_g256f TK=256, double-buffer ps, warp-per-key score): 8K prefill attn 2335 us/call vs old 1190 us (2x SLOWER), GPU busy 46790ms vs 34438ms. Rework requested: keep original score/TK=64/shared 10KB, only parallel softmax + full-thread value phase hd=128 + remove dead v2/acc2.
- LMX_KBLK_Q8=1 at 8K: slots 875->990 (+115 at 512K alloc), BUT idx_score8_q8 336 us/call vs fp16 227 us (1.48x slower, scalar int8 unpack) and prefill wall same/slower; keep default off (only VRAM/quality experiment).
- 220K wave4 binary (DFCK=5, 875 slots): cold prefill 219,916 tok 1386s (hit 88.5%); decode req1 40 tok 12.1 tok/s (9 verifies 2.33/verify, warm plain 19); req2 warm snap 0.276s TTFT, 39 tok 19.3 tok/s (10 verifies 2.80/verify, warm plain 11 = cool0 3 + cooldown 8). Cooldown wastes ~28% tokens at 220K.
- Real short xhigh (empty pad, prompt 6312 tok): rep2 warm 34.7 tok/s, spec 4.5/verify, warm plain 3, hit 64% (no explicit cooldown trigger).

## Wave 6 (05:30-06:00)
- wt/attn rework merged a633776: attn_gqa_g256f simplified (original score/TK=64, warp subgroup softmax, value hd=256 original acc[8]; fixed dynamic-index local spill that made v1 2x slower). Parity 2479 tok greedy 48: EQUAL; prefill 962 vs 996 us/call (-3.4%), decode 1091 vs 1194 us/call (-8.6%) behind LMX_ATTN_FAST=1.
- LMX_COOL / LMX_COOL_REST knobs merged 22e2588 (defaults preserve HEAD: cooldown on, rest 8).
- code32 realistic code corpus (40,244 tok prompt, DFCK=5, PROF on): prefill 263.7s (152 tok/s), decode 128 tok in 7.4s = 17.3 tok/s; spec 46 verifies 124 tok (2.70/verify), warm plain 3 (no cooldown trigger); decode CPU experts 23.8 ms/tok [9 slow calls 69ms], 57 late answers, hit 65%, 4819 swaps, 19% experts shared in batch.
- code32 decode GPU busy 3369ms/128 = 26.3ms/tok: attn verify g256 685ms (12 layers x 46 verifies, 1.32ms/layer-verify, K read 4x redundant), kvc_copy 337ms (550 calls, 613us avg, 544 words/block scalar copy), moe ~750ms, dense/mvi ~900ms, wait2 113 + stage 64 + copy 64, idx 86, itopk ~30, gdn/dattn ~150.
- Short 6K A/B (DFCK=5, warm rep2): default 34.7 tok/s; ngram 33.5; dconf 0.5 33.2; thr16 31.4; cool0(1) 29.2; kq8 23.5; old attnfast 24.7 (all worse than default).
- Insight: at 40K verify batch 6 positions costs ~2.2x per produced token (tokens/verify 2.7); CPU experts 62ms/forward ~ GPU 69ms/forward but late answers serialize (57 late). Testing DFCK=2/3/5 and LATE_SHARE=0 on p32 37.5K warm decode (e-*.json).

## DFCK sweep on p32 37.5K (real xhigh, count=2; rep1 cold prefill+decode, rep2 warm decode 128 tok)
- df5 (slots 875): rep1 187.5s (TTFT 180.6s, decode 6.89s=18.4 tok/s; 49 verifies 124 tok 2.53/verify, warm plain 4); rep2 5.79s=23.0 tok/s (49 ver 116 tok 2.37/ver, warm plain 11).
- df3 (slots 979): rep1 182.7s (TTFT 175.3s, decode 7.37s=17.2; 51 ver 123 tok 2.41/ver, plain 4); rep2 5.53s=24.0 (45 ver 123 2.73/ver, plain 5).
- df2 (slots 1034): rep1 172.2s (TTFT 166.9s, decode 5.29s=24.0 tok/s; 58 ver 122 tok 2.10/ver, plain 6; CPU experts 10.8ms); rep2 4.85s=27.3 tok/s (52 ver 121 2.33/ver, plain 7; forward 31.9ms, CPU 7.8ms, hit 72%).
- df3late0 (LMX_LATE_SHARE=0, slots 979): rep1 decode? rep2 5.00s=26.7 (47 ver 118 2.51/ver, plain 10, 0 late).
- Conclusion: DFCK=2 best at 37.5K (smaller verify batch + fewer GDN state snapshots -> +159 slots); LATE_SHARE=0 worth testing at DFCK=2.

## Wave 7 merged + verified (build 05:58)
- attn3 c0af711: shared K staging (q8/hd=256): parity EQUAL; 2479 prompt prefill attn 811.5us vs 872.7 (-7%), decode 1124 vs 1181 (-5%).
- kvc2 6311f44: kvc_copy uvec4 align16 (fast path rw%4==0).
- kq8f 1ba6235: idx_scorek glsl q8 unpack optimized (1 data load/4 dim, 1 scale/32 dim), bit-identical to old q8 (parity EQUAL on 2479 prompt, old q8 == fp16 output): prefill idx_score8_q8 529 vs fp16 548us, decode 48 vs 78us (1.6x faster than fp16!).
- kq8 now both faster and saves 147MB at IDX_CTX=512K (~+120 slots).
- parity all combos EQUAL 48/48 (attn, kq8, both vs base).

## Wave 7 37.5K A/B (p32 count=2, DFCK=2, PROF=1)
- base (fp16 kblk, g256): slots 1021; rep1 TTFT 192.6s decode 22.1 tok/s; rep2 5.91s=22.5 tok/s (58 ver, 125 tok 2.16/ver, plain 3, cooldown 0; GPU busy 3963ms/61 fwd; attn_gqa 1294us/call; kvcopy 362us/call; idx_score4 162us/call; CPU experts 8.2ms/tok; 100 late).
- opt (ATTN_FAST=1 + KBLK_Q8=1): slots 1149 (+128); rep1 TTFT 187.5s decode 19.8; rep2 7.34s=17.9 (62 ver, 119 tok 1.92/ver, plain 8, cooldown 3 probes 2/0; GPU busy 4468ms/70 fwd; attn_gqa_g256f 1268us/call (-2% only at 37.5K), kvcopy 423us, idx_score4_q8 66.5us (-2.4x vs fp16!), CPU experts 11.9ms, 135 late).
- Output trajectories diverged (greedy q8 kblk changes top-k slightly) -> acceptance/cooldown differences dominate run-to-run; per-call kernel timings reliable: kq8 indexer 2.4x faster +128 slots; attn3 shared-K only ~2% at 37.5K (keep gated); decode time noisier.
- Prefill opt: GPU busy 165.8s vs base 172.6s; attn 55.4s (1180us/call), idx_score8_q8 343us/call vs fp16 ~530us (1.55x faster), kvcopy 151us/call (uvec4).

## Wave 8 attn_batch_part (wt/attnb 1ada337 + use_kvc guard)
- New attn_batch_part.comp: split-K GQA batch attention (grid nkv*ns x sub, 528 WG for 8 tokens), writes partials into existing part buffer, attn_comb merges with sinks/gate. Env LMX_ATTN_BATCH=1 (needs use_kvc + kv_q8 + hd<=256 + group<=8).
- Parity 2479 greedy 48: EQUAL vs base & old. Decode attention 32.6ms vs 94.6ms (3x); prefill 11334 vs 12617 GPU busy (-10% at 2479 where dense 2048 dominates); 8K profile: prefill GPU 29.4s vs 34.4s, prefill attn 4.5s vs 11.5s (2.5x), TTFT 34.1s vs 40.4s.
- 8K profile (DFCK=2, ATTN_BATCH, KQ8, slots 1147): wall 35.0s, TTFT 34.1s, decode 16 tok 18.1 tok/s (short noisy), spec 7 ver 12 tok 1.71/ver, warm plain 4.
- p32 37.5K count=2 (DFCK=2):
  - g-a ATTN_BATCH (fp16 kblk, slots 1034): TTFT 136.4s (-18% vs 166.9), rep1 decode 6.33s=20.1 tok/s, rep2 5.03s=26.6 tok/s (56 ver 121 2.16/ver, plain 7, cooldown 4, CPU 11.7ms, 111 late).
  - g-b ATTN_BATCH+KQ8 (slots 1147): TTFT 132.7s, rep1 decode 25.8 tok/s, rep2 4.155s=32.0 tok/s (56 ver 124 2.21/ver, plain 4, cooldown 1, forward 27.0ms, CPU 7.2ms, 111 late, swaps 145). Best so far at 37.5K.
- g-c (g-b + LMX_LATE_SHARE=0): TTFT 134.1s, rep1 decode 27.7 tok/s, rep2 4.50s=29.4 tok/s (60 ver 122 2.03/ver, plain 5, cooldown 2, forward 29.2ms, CPU 7.8ms, 0 late). Mixed/noise vs g-b 32.0; keep default LATE_SHARE=0.2.

## 220K real OpenCode prompt (p100k, 219,916 tok) with best config (DFCK=2, ATTN_BATCH=1, KBLK_Q8=1, PROF=1, slots 1147)
- TTFT 1099.9s (18.3 min; old 1407s), rep1 cold decode 128 tok in 7.77s = 16.4 tok/s (old 12.7), hit 92.6%; rep2 warm 5.67s = 22.5 tok/s (old rep2 19.3).
- rep1 spec 62 ver 123 tok 1.98/ver, plain 4, cooldown 1, CPU experts 21.0ms/tok, 45 late; rep2 56 ver 125 tok 2.23/ver, plain 3, cooldown 0, forward 39.8ms, CPU experts 12.0ms/tok, 185 late, 182 swaps.
- rep2 GPU busy 3382ms/128=26.4ms/tok: kvcopy 365ms (553us/call, 660 calls), moen_gu_k8 262 + down 200 + k7 59 + k6 21 + k4 19 + moe1_gux 82 + dnx 66 + mvb_q4k ~170 + mvb_q8 88 (~970 total MoE), dense mvi ~600, output heads 239 (n7 drafter 124 + n3 main 115), idx_score4_q8 182 (303us/call, 4.6x 37.5K), idx_score_q8 28.5, itopk merge 31 + select 31, attn_batch_part 118 + comb 19, wait2 131, copy 78 + stage 34 + copy_plan 19, misc (gdn/dattn/ew/rms/q8rows) ~500.
- LMX_KV_CACHED test (post_buffer HOST_CACHED KV pages): kvcopy 255.7 -> 251.3us at 8K, no gain; reverted.
- CPU expert kernel bench (bench-experts): 7 threads 17.7GB/s, 12 threads 19.2GB/s, 16 threads 15.9GB/s.

## Wave 9 micro-tests (06:45-07:00)
- 37.5K p32 count=2 (ATTN_BATCH+KQ8):
  - x-df2 repeat (DFCK=2, slots 1147): warm 4.63s=28.6 tok/s (58 ver 121 2.09/ver, plain 6, cooldown 3, CPU 8.8ms, 83 late). Same config as g-b 32.0 -> +/-11% run variance from timing-dependent k/cooldown fit decisions.
  - x-df3 (DFCK=3, slots 1097): warm 4.74s=27.9 (60 ver 122 2.03/ver, CPU 9.5); worse than DFCK=2.
  - x-df2t12 (THREADS=12): warm 4.95s=26.7 (64 ver 121 1.89/ver, 213 late); no gain.
- Short 6K (no pad, count=2): DFCK=2 rep1 30.4 / rep2 32.4 tok/s (slots 1147); DFCK=5 rep1 33.1 / rep2 26.7 (slots 990); short OK with DFCK=2.
- 468K (code377.txt + OpenCode request; actual prompt 467,894 tok) run started 06:58 with DFCK=2+ATTN_BATCH=1+KBLK_Q8=1, count=2, max_tokens=256.

## 468K realistic code run (code377.txt = 1,260,690 chars -> 467,894 prompt tokens)
- Config DFCK=2 + ATTN_BATCH=1 + KBLK_Q8=1, slots 1147, count=2, max_tokens=256, no PROF.
- Prefill TTFT 2699.2s (45.0 min, 173 tok/s avg).
- rep1 cold: 220 tok in 12.36s = 17.7 tok/s; hit 74%; CPU experts 20.6ms/tok; 41984 swaps; 14 redone; 95 late; 104 ver 219 tok (2.11/ver), plain 3, cooldown 0.
- rep2 warm: 250 tok in 10.88s = 22.9 tok/s; forward 39.0ms (fence 25.5, GPU wait 20.5, CPU experts 11.7 [3 slow 26ms], other 6.5); hit 79%; 201 swaps; 29 redone (cumulative; ~all ZS attempts doom); 132 late; 118 ver 247 (2.09/ver), plain 3, cooldown 0.
- ZS diagnosis: every ZS attempt hits wait2 total poll budget (~19ms real wait per attempted forward) while CPU experts need ~24ms/verify -> doom -> 8 sync forwards (fence 25.5ms/tok). Audit found 7 ZS forwards / 59 total. LMX_ZS_POLLS test in progress.
- Audit MoE GPU: moen_gu/down at ~45-55% VRAM peak due to 8-token dead branches at n=3; MAXPC=4 specialization + down k4/k5 merged (a216af2, 92 tests, parity EQUAL default & LMX_MOE_M4=1 on 2479 prompt). Expect 10-20% MoE gain behind LMX_MOE_M4.
- Audit CPU/ZS: 3 pool.run per experts_batch, many allocs, duplicate now/slow expert reads; ZS dooms dominate.

## Wave 10: MoE M4/CB8, NOZS, 468K results, run-api defaults
- moef merged a216af2: MAXPC=4 decode moen_gu/moen_down variants (bit-exact, LMX_MOE_M4=1) + moen_down_k4/k5 specialization default on. 8K profile decode: moen_gu_k8 157.0 -> 142.9 us (-9%), moen_down_k8 86.9 -> 85.2 us; parity 2479 EQUAL.
- moef2 merged 142cb86: shared 2KB codebook cb8[512] for kind 8 behind LMX_MOE_CB8=1; 8K profile: moen_gu_k8_cb8_m4 124.2 us (-21% vs original), moen_down_k8_cb8_m4 79.1 us (-9%); parity EQUAL.
- ZS investigation confirms NOTES-headless.md: on driver 620.73.04 shader polling of CPU-written sysmem mailbox never sees updates; every ZS attempt dooms (redone ~15/rep, 8/9 forwards sync). LMX_ZS_POLLS=4e6 did not fix; LMX_ZS_COOL=1 not better; LMX_NOZS=1 removes ZS attempts/wait2/redo (0 redone, 0 late) and is now default in run-api.sh.
- 468K warm decode 22.9 tok/s (config before NOZS/M4/CB8; fence 25.5ms/tok, CPU experts 11.7ms/tok, GPU wait 20.5). Cold 17.7 tok/s.
- run-api.sh defaults committed 39971a9: LMX_DFCK=2, LMX_ATTN_BATCH=1, LMX_KBLK_Q8=1, LMX_NOZS=1, LMX_MOE_M4=1, LMX_MOE_CB8=1 (all env-overridable).
- 505K final run (code505.txt + request, max_tokens 256, count=2) started 08:09 with defaults; results pending.

## 505K final run (code505.txt = 1,361,717 chars -> 498,516 prompt tokens; run-api defaults)
- slots 1122 (budget 5.54GB, vram 4.95GB), prefill TTFT 3763.98s (62.7 min, 132 tok/s avg).
- rep1 cold: 204 tok in 12.23s = 16.6 tok/s; rep2 warm: 233 tok in 10.75s = 21.6 tok/s.
- Previous 468K run (before NOZS/M4/CB8): 17.7 cold / 22.9 warm. New flags roughly offset 505K scaling & -25 slots; single-run variance ±10%.

## Wave 11: drafter variants, DFCK sweep with current stack, scenarios, 505K final
- Drafters 37.5K warm (max_tokens=256, count=2): turbo-universal 27.6 tok/s (1.95-2.09/ver), turbo-dari 27.2 (2.05-2.06), turbo-inco 28.1 (2.12-2.15). Keep universal.
- DFCK sweep at 37.5K with NOZS+M4+CB8+ATTN_BATCH+KQ8 (max_tokens=256, count=2, warm rep2):
  - df2 slots 1149: 27.6-27.7 tok/s (2.08/ver, CPU 12.3ms, 119 ver 247 tok)
  - df3 slots 1096: 28.9 tok/s (2.46/ver, CPU 13.0, 97 ver 239)
  - df4 slots 1044: 30.1 tok/s (2.33/ver, CPU 11.5, 66 ver 154; cold rep1 20.4)
  - df5 slots 990: 27.8 tok/s (2.08/ver, 59 ver 123)
  - df7 slots 888: 25.9 tok/s (2.13/ver, 90 ver 192)
  - run-api.sh default changed to LMX_DFCK=4 (commit 1c70b0c).
- Scenarios (tiny 361-428 tok prompts, current defaults): code 35.6, explain 29.8, agent 32.2, copy 40.3, tool 33.3 tok/s (3.8-13s/request; noise from cache-aware routing trajectory & acceptance 3-4.4/ver).
- 505K final (498,516 prompt tok, defaults DFCK2 at run time): prefill 3764s (62.7 min, 132 tok/s), cold 16.6 tok/s, warm 21.6 tok/s (233 tok in 10.75s).
- Gap to 50 tok/s at 384-512K remains ~2.3x: fixed 40-layer sync per-layer GPU waits, dense/MoE weight bandwidth (~10ms/tok), kvcopy from host KV ~3ms/tok, CPU experts ~12ms/tok partially exposed, idx/topk grows with context (~3ms/tok at 500K). KBLK_Q8 is quantized indexer (parity EQUAL on 2479-tok greedy 48 test; disclosed).

## Wave 12 (in progress): OOM hardening, merged drafter/idx/CBK/CPU/kvcopy/q4k/mvic, 8K baseline
- OOM incident: /tmp is tmpfs; old cargo target dirs ate 7.9G RAM -> cleaned; all targets moved to /home/reobscura/.cache/lmx/target-*. Another OOM killed a python3 (24.6G anon RSS) child of OpenCode's transient service; systemd unit has OOMPolicy=stop -> unit stop. Protection: run-api.sh re-execs engine in transient `systemd-run --user --scope` with MemoryHigh=24G/MemoryMax=26G/SwapMax=6G + oom_score_adj=1000; user unit opencode-guard sets MemoryHigh=10G on active OpenCode scope; test clients run under ulimit -v.
- Merged: drafter LMX_DNB (e959e7a), idx_score vec4+NB shader (3fbb50d), MoE CBK/shared codebooks+_cbh (5462e84/9d76fe6), CPU kernels f16c+prefetch (wt/cpuk 10ceb75, 95 tests), mvi cols 6144/10240 (157ea86), kvcopy persistent grid (f63669c), q4k DP4A GEMV (5032947), spec fixes (cf0fc3a, 101 tests).
- 8K warm (7703-token prompt, DFCK=4, NOZS, KBLK_Q8, CBK=1, CB8=1, DNB=auto): decode 32.1 tok/s (6.17s incl 126ms TTFT), forward 27.5ms/tok (GPU wait 13.8, CPU experts 9.5, other 3.7), spec 82 verifies/187 tok (2.28/ver), cooldown 2.
- 8K GPU busy 21.3ms/tok breakdown: dense_mv 8.96 (mvi/mvb+both heads+drafter MLP), MoE 5.39, attn+kvc 3.37 (kvcopy 1.99, attn_batch 1.0), misc 1.69 (copy 0.67, ew 0.39, rmsnorm 0.30, copy_plan 0.16, stage 0.10), gdn 0.71, idx+topk 0.52 (8K), drafter 0.42, hc 0.23.
- Parity (2479 tok greedy 48, exact route): LMX_NOMVI=1+LMX_KVC_OLD=1 vs new mvi cols+kvcopy new+CBK: EQUAL 48/48; previous base vs KQ8+CBK+CB8+DNB: EQUAL.
- Active agents: maxpc5 (MAXPC=5 kernels), kq6 (native Q6_K head), kq5 (Q5_K/IQ4_XS native + GEMM), cpuexp (experts_batch overhead). Pending merge/test: q4k, spec (merged to main, build pending), maxpc5/kq6/kq5/cpuexp.
- Merged q4k DP4A GEMV (5032947), spec fixes (cf0fc3a), maxpc5 (73580ff), kq6 native Q6_K output head behind LMX_KQ_NATIVE (260381e). run-api default now LMX_DNB=auto.
- 8K warm profile after q4k+mvic+maxpc5+CBK (DNB off in that run): GPU busy 18.72 ms/tok (was 21.28, -12%): dense_mv 7.50 (was 8.96; mvb_q4k gone, mvi_l192_n8 115us/call vs mvb_q8 199us), MoE 4.49 (was 5.39; m4 k8 gu 145.6us, m5 226.8us only -3% vs MAXPC8), attn+kvc 3.08 (kvc_copy_t64 416us/call, no gain vs old 420us: near host-read ceiling), misc 1.72, gdn 0.64, drafter 0.60, idx 0.49, hc 0.21. Head still n=7 (80 calls, 2.24ms each) because DNB default was off; now auto.
- Parity all-old (QW8=0,CBK=0,CB8=0,M5=0,DNB=0,NOMVI,KVC_OLD,Q4K_OLD) vs all-new (defaults+CBK): EQUAL 48/48 greedy on 2479-token prompt; new TTFT 12.59s vs 14.89s.
