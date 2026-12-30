<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Tierfall Engine — Rust + Vulkan Inference for Qwen4-35B-A3B" />
</p>

<p align="center">
  <sub>
    <a href="#topology">TOPOLOGY</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#zero-stall">ZERO-STALL</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#indexer">INDEXER</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#mtp">MTP</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#performance">PERFORMANCE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#quick-start">QUICK START</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#reference">REFERENCE</a>
  </sub>
</p>

<br />

<p align="center">
  <strong>A Rust + Vulkan inference engine built around Qwen4-35B-A3B on desktop GPUs.</strong>
</p>

Tierfall runs **Qwen4-35B-A3B** (`qwen4exp` — 30 Gated DeltaNet + 10 QSA full-attention layers, native `blk.40` MTP head) with a **512K-token context** on a **6–8 GB GPU**. It keeps hot experts and attention metadata in VRAM, executes cold experts on the CPU in parallel, and stores the long-context KV cache in host RAM — exposed through an OpenAI-compatible HTTP API with no CUDA, no ROCm, and no Python runtime.

> [!NOTE]
> **Status:** experimental research engine, tuned for Qwen4-35B-A3B on RTX 2060/3070-class hardware. The primary target of **50 tok/s decode at 200–256K context on RTX 2060 6 GB** is **achieved**: **55.2 tok/s warm decode at 252K** (**62.1 tok/s at 36.5K**, **68.9 tok/s at 11.7K**) with `--profile 256k-zs`. 384–512K remains supported via `--profile 512k`.

<br />

<a id="topology"></a>

### Memory &amp; Dual-Path Execution

**512K context doesn't belong in 6 GB of VRAM — only the active working set does.**

Q8 KV pages reside permanently in system memory (`LMX_KV_HOST=1`). Dedicated Vulkan `kvc_copy` compute shaders pull only the small set of selected top-k pages into VRAM on each pass. Meanwhile, hot experts fire directly on the GPU with usage-based hysteresis residency, and cold expert misses never stream weights across PCIe (`LMX_STREAM=0`) — only the compact activation vector crosses to CPU threads running AVX2 in parallel before both partial sums merge back.

<p align="center">
  <img src="assets/topology.svg" width="100%" alt="Tierfall — Host KV Gather and Dual-Path MoE Execution" />
</p>

<p align="center">
  <img src="assets/divider-cloud.svg" width="100%" alt="" />
</p>

<a id="zero-stall"></a>

### Zero-Stall CPU Experts

**CPU misses hide behind the GPU, not in front of it.**

By default (`LMX_NOZS=1` in `run-api.sh`) every layer waits synchronously for its cold experts. With `LMX_NOZS=0 LMX_ZS_BAR=1`, the GPU records per-layer routing into a BAR mailbox, launches `wait2` polling, and keeps issuing later layers while a CPU service loop parses routes, runs AVX2 experts, and posts results back. `LMX_LATE_SHARE=0.2` defers a share of miss experts so they execute during otherwise idle CPU slots; hidden states `m` travel through a dedicated sysmem buffer (`zsm`), while flags, headers, and `y` stay in BAR. The path's VRAM footprint (guard snapshots, mail, late, zsm) is reserved before expert-slot planning, so the cache never falls into VRAM pressure.

In local tests the path is deterministic across runs, matches the synchronous path at KL 1.8e-5–1.9e-4 with identical top-1, and recovers cleanly from forced `doom/redo` stress (201 redos, 0 errors). It remains strictly opt-in: `LMX_NOZS=0` is required, while unset or `1` keeps the synchronous path byte-identical. With `LMX_ZS_BATCH=1` hit experts run through the batched `share1` → `moen_*` path (fewer GPU dispatches) and `LMX_DECAY=0.98` keeps the warm expert cache above ~93% hit rate. Latest clean measurements (display on the iGPU, 2 366 expert slots at 256K) reach **42.8 tok/s at 252K**, **52.2 tok/s at 36.5K**, and **51.6 tok/s at 11.7K**. Against the synchronous baseline measured earlier (1 951 slots): +24% at 253K (38.9 vs 31.4 tok/s), +31% at 37.5K (44.9 vs 34.3), +35% at 12.7K (60.2 vs 44.6).

<p align="center">
  <img src="assets/zero-stall.svg" width="100%" alt="Tierfall — Zero-Stall CPU Experts" />
</p>

<br />

<a id="indexer"></a>

### Long-Context Indexer

**At half a million tokens, memory layout determines whether attention scoring is instant or stalled.**

Two env-gated kernels strip out the dominant QSA bottlenecks while keeping baseline behavior byte-identical when turned off. `LMX_KBLK_SOA=1` transposes indexer K-blocks from strided AoS into contiguous Structure-of-Arrays (**~9× faster score pass** on 500K-scale microbench), turning disjoint hops into a single coalesced scan. `LMX_TOPK_COMPACT=1` filters candidates through an exact GPU compaction pass with overflow fallback.

<p align="center">
  <img src="assets/indexer.svg" width="100%" alt="Tierfall — AoS to SoA Indexer and Exact Top-K Compaction" />
</p>

<br />

<a id="mtp"></a>

### Speculative Decoding

**Verify two tokens in the time it takes to decode one.**

With `LMX_MTP_API=1`, Tierfall activates Qwen4's built-in `blk.40` multi-token prediction head (`LMX_MTP_N=2` measured best — 2.1–2.7 tokens/verify; `N=1` remains available). On each forward pass, the draft head predicts ahead and the main 40-block model verifies the drafts in parallel. Greedy verification reads only each row's argmax token from the GPU (`LMX_VERIFY_ARGMAX=0` restores the full-logits scan), and batched `eh_proj` projects the draft hidden states in one pass. Sampled generation (`temperature > 0`) remains exact through residual rejection sampling — rejected drafts are cleanly resampled rather than degrading output quality.

<p align="center">
  <img src="assets/mtp.svg" width="100%" alt="Tierfall — Native blk.40 MTP Speculative Decoding" />
</p>

<p align="center">
  <img src="assets/divider-cloud.svg" width="100%" alt="" />
</p>

<a id="performance"></a>

### Measured Performance

**Real end-to-end HTTP numbers from OpenCode-shaped requests on a 6 GB card.**

Measured on the development box: **Ryzen 7 5700G (8C/16T, AVX2), 30 GiB RAM, RTX 2060 6 GB (Vulkan)** with the display on the iGPU so the full dGPU stays free, Qwen4-35B-A3B `sc117-gsq-iq3_s`, `LMX_KV_HOST=1`, native MTP (`LMX_MTP_API=1 LMX_MTP_N=2`), `LMX_TOPK_COMPACT=1 LMX_KBLK_SOA=1`, zero-stall CPU experts (`LMX_NOZS=0 LMX_ZS_BAR=1 LMX_LATE_SHARE=0.2 LMX_ZS_BATCH=1 LMX_DECAY=0.98`). Short/medium contexts use `CTX=524288` with `LMX_MARGIN_MB=160` (2 334 slots); the 220–253K row uses the 256K profile (`CTX=262144`, `LMX_IDX_CTX=262144`, `LMX_MARGIN_MB=120`, `LMX_KVC_BLOCKS=16384`, `LMX_PREFILL_SWAPS=0.5`, 2 366 expert slots including the ZS VRAM reserve). The dashed amber ceiling marks the RTX 2060 6 GB goal at 200K — not a claim of current throughput.

<p align="center">
  <img src="assets/telemetry.svg" width="100%" alt="Tierfall — Measured Decode and Prefill Throughput" />
</p>

| Context | Warm decode | Cold prefill | Notes |
|---:|---:|---:|---|
| 11.7K | **68.9 tok/s** (rep1: 69.3) | ~265 tok/s | 128-token completion, 2 420 slots, 94.7% hit, 2.27 tok/verify, verify 27.98 ms |
| 36.5K | **62.1 tok/s** (rep1: 64.4) | ~279 tok/s | 128-token completion, 2 420 slots, 94.9% hit, 2.17 tok/verify, verify 29.86 ms |
| 252K | **55.2 tok/s** | 215.1 tok/s | 252 368 prompt tokens, 128-token completion, 2 420 slots, 95.4% hit, 2.27 tok/verify, verify 34.09 ms |

At 252 368 prompt tokens (`--profile 256k-zs`, clean un-profiled run, RTX 2060 6 GB with display on AMD iGPU): warm decode reaches **55.2 tok/s** (128 tokens in 2.49 s, TTFT 170.6 ms, forward 14.9 ms/token: fence 2.4, GPU wait 10.8, CPU experts 2.9, host/other 1.2, 0 redone). Native-MTP stats: 2.27 tok/verify (71 accepted / 112 drafted), draft 6.46 ms/verify (2.85 ms/tok), verify 34.09 ms/verify (down from 42.71 ms/verify baseline!), maintain 0.43 ms. Key wins over the 42.8 tok/s baseline (+29.0% at 252K): `HOST_CACHED` `zsm` readback + routing header packing (`wait2` 29.9 → 0.17 ms/ver), `sg` fusion into `route1` + fused `moe_fin_late`, GPU `dmax` for greedy MTP draft, `LMX_ZS_NOGUARD=1` (+51 VRAM slots), `LMX_IDX_DP4A=1`, and custom INT8 DP4A IQ3_S MoE kernels (`moen_gu_dp4a` / `moen_down_dp4a`). Full harness: [`scripts/bench_opencode.py`](scripts/bench_opencode.py).

<p align="center">
  <img src="assets/divider-cloud.svg" width="100%" alt="" />
</p>

<a id="quick-start"></a>

### Quick Start

Build the Rust binary with `glslang` (16.x) to compile the Vulkan 1.3 compute shaders, place a Qwen4 variant under `$LMX_MODELS/qwen4-35b-a3b/<variant>/`, and launch the headless API server on port `8789`. If your models still live under `~/.local/share/LocalMaxxer/models`, `run-api.sh` falls back automatically.

```bash
# 1. Build
cd engine
LMX_GLSLANG=/usr/bin/glslang cargo build --release

# 2. Put a model variant under $LMX_MODELS/qwen4-35b-a3b/<variant>/
#    Default variant: sc117-gsq-iq3_s
#    Example download script: ./scripts/download-model.sh (UD-IQ4_XS; set VARIANT=sc117-ud-iq4_xs)

# 3. Run the headless API with a built-in profile (port 8789)
./scripts/run-api.sh --profile 256k-zs   # 256K zero-stall + DP4A (fastest: 55.2 tok/s @ 252K)
./scripts/run-api.sh --profile 256k      # 256K synchronous path
./scripts/run-api.sh --profile 512k      # 512K safe synchronous path
```

**Built-in profiles** (`--profile` / `TIERFALL_PROFILE` / `PROFILE`; explicit `LMX_*` env vars always override preset defaults):

| Profile | Context | Mode | Key defaults |
|---|---:|---|---|
| `512k` | 524 288 | sync | `LMX_NOZS=1`, `LMX_MARGIN_MB=200`, `LMX_KVC_BLOCKS=32768` |
| `256k` | 262 144 | sync + MTP | `LMX_NOZS=1`, `LMX_MARGIN_MB=160`, `LMX_MTP_API=1`, `LMX_MTP_N=2`, `LMX_KBLK_SOA=1`, `LMX_TOPK_COMPACT=1` |
| `256k-zs` | 262 144 | ZS + MTP + DP4A | `LMX_NOZS=0`, `LMX_ZS_BAR=1`, `LMX_ZS_NOGUARD=1`, `LMX_ZS_BATCH=1`, `LMX_IDX_DP4A=1`, `LMX_MOE_DP4A=1`, `LMX_LATE_SHARE=0.2`, `LMX_DECAY=0.98`, `LMX_MARGIN_MB=120` |

**Safety (Linux OOM protection):** on startup, `api` and `generate` call `os::install_oom_guard()`, setting `/proc/self/oom_score_adj = 1000` and launching a 500 ms `MemAvailable`/`VmRSS+VmSwap` watchdog thread (`LMX_MEM_GUARD=0` disables; `LMX_MEM_GUARD_MIN_AVAIL_MB=2048`, `LMX_MEM_GUARD_MAX_MB=24576`) that cleanly exits the engine process with code `137` before the kernel OOM-killer can target desktop/system processes.

Verify the endpoint with a standard OpenAI-compatible request (streaming, non-streaming, tool calls, `/v1/models`, `/stats`, and idle-load control are built in):

```bash
curl http://127.0.0.1:8789/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":16}'
```

Point coding agents such as **OpenCode** directly at the local endpoint:

```jsonc
{
  "provider": {
    "tierfall": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8789/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4 35B-A3B (Tierfall)", "limit": { "context": 524288, "output": 16384 } }
      }
    }
  }
}
```

<br />

<a id="reference"></a>

### Reference

<details>
  <summary><strong>Requirements</strong></summary>

  <br />

| Component | Specification |
|---|---|
| **GPU** | Vulkan 1.3, 6 GB VRAM minimum; 8 GB recommended |
| **RAM** | 16 GiB minimum for 64K; 32 GiB recommended for long context |
| **Storage** | NVMe SSD for model files (Qwen4 IQ3_S is ~18–30 GB) |
| **Build** | Rust toolchain and `glslang` (16.x) to compile the compute shaders |

</details>

<details>
  <summary><strong>Features (full summary)</strong></summary>

  <br />

- **Qwen4-35B-A3B (`qwen4exp`)** — 40 blocks (30 Gated DeltaNet + 10 QSA full-attention layers), native `blk.40` MTP head support.
- **Host-RAM KV cache** — Q8 KV pages live in system memory; GPU gathers the small working set with dedicated Vulkan compute shaders, allowing **512K context on 6 GB VRAM**.
- **Expert cache in VRAM** — per-layer hot-expert slots sized to available VRAM, with usage-based residency, hysteresis (`LMX_DECAY`, default 0.995), optional nested slot classes (`LMX_NESTED`), and parallel CPU execution for cold experts.
- **Zero-stall CPU experts (experimental)** — `LMX_NOZS=0 LMX_ZS_BAR=1 LMX_LATE_SHARE=0.2` overlaps cold-expert execution with GPU layers through a BAR mailbox plus sysmem hidden-state buffer, with ZS VRAM reserved before slot planning (+24–35% warm decode; deterministic, KL 1.8e-5–1.9e-4 vs the synchronous path).
- **Native MTP speculative decoding** — `LMX_MTP_API=1` uses the model's built-in multi-token-prediction head (`LMX_MTP_N=2` measured best), with a greedy argmax-verify fast path, batched `eh_proj`, and sampled decoding for `temperature > 0` via residual rejection sampling.
- **Long-context indexer optimizations** — `LMX_KBLK_SOA=1` transposes indexer K-blocks to SoA (~9× faster score on 500K-scale microbench); `LMX_TOPK_COMPACT=1` uses exact top-k compaction with overflow fallback.
- **Engine tuning** — paged KV cache with monotonic per-layer LRU steps, `kvc_copy` kernels, batched prefill, fused `attn_comb` and MoE paths, bit-exact SIMD CPU expert combine, and env-gated knobs for every experiment (old behavior remains byte-identical with flags off).
- **OpenAI-compatible headless API** — streaming/non-streaming chat completions, tool calls, `/v1/models`, `/stats`, and an idle-load control; no Electron/GUI dependency.
- **Rust + Vulkan only** — no CUDA, no ROCm, no Python runtime.

</details>

<details>
  <summary><strong>Configuration (29 environment variables)</strong></summary>

  <br />

All environment variables keep the `LMX_` prefix for compatibility with existing scripts and the benchmark harness.

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8789` | HTTP listen port (`run-api.sh`) |
| `MODEL` | `qwen4-35b-a3b` | Model id |
| `VARIANT` | `sc117-gsq-iq3_s` | Variant directory under `$LMX_MODELS/qwen4-35b-a3b/` |
| `CTX` | `524288` | Context window |
| `LMX_MODELS` | `~/.local/share/tierfall/models` | Model root directory |
| `LMX_KV_HOST` | `1` in `run-api.sh` | Keep long-context KV in host RAM |
| `LMX_MARGIN_MB` | `200` | VRAM safety margin (`160` tuned for the 256K profile with the ZS reserve; `120` when the dGPU is clean — 2 366 slots) |
| `LMX_KVC_BLOCKS` | `32768` | KV page table capacity (tuned `16384` for the 256K profile) |
| `LMX_IDX_CTX` | `524288` | Indexer/scratch token cap (set `262144` with `CTX` for the 256K profile; frees ~185 MB VRAM) |
| `LMX_STREAM` | `0` | `0` = cold experts on CPU; >0 streams experts over PCIe (slow) |
| `LMX_MTP_API` | off | `1` = use the model's native MTP head for speculation (needs `LMX_MTP`) |
| `LMX_MTP` | unset | Path to the main GGUF that contains `blk.40.*` MTP tensors |
| `LMX_MTP_N` | `2` | MTP draft depth; `2` measured best (2.1–2.7 tokens/verify), `1` remains available |
| `LMX_TOPK_COMPACT` | off | `1` = exact compact top-k on GPU |
| `LMX_KBLK_SOA` | off | `1` = SoA K-block layout for the QSA indexer |
| `LMX_DRAFTER` | auto | Turbo drafter directory (`turbo-universal`, `turbo-dari`, `turbo`) |
| `LMX_DVOCAB` | target vocab | Drafter head rows (`248320` for full-vocab Qwen4) |
| `LMX_PREFILL_SWAPS` | `4` | Expert-cache swaps per prefill token (`0.5` tuned for the 256K profile) |
| `LMX_NOTURBO` | unset | `1` = do not load the Turbo drafter |
| `LMX_NOZS` | off (`1` in `run-api.sh`) | `0` = enable zero-stall CPU experts (use with `LMX_ZS_BAR=1`); unset or `1` = synchronous cold-expert path |
| `LMX_ZS_BAR` | off | `1` = place zero-stall mailboxes in BAR (host-visible device-local memory) |
| `LMX_LATE_SHARE` | `0.2` | Share of miss experts deferred to the ZS late queue while the GPU keeps running |
| `LMX_LAG` | `3` | Layer lag for late-expert handoff |
| `LMX_ZS_BATCH` | off | `1` = force the batched hit-expert path (`share1` → `moen_*`) in the zero-stall path |
| `LMX_DECAY` | `0.995` | Per-token decay of expert residency counts (clamped 0.9–1.0); `0.98` measured best for warm 256K decode (94–95% hit) |
| `LMX_NESTED` | off | `1` = nested slot classes packed by physical bytes |
| `LMX_VERIFY_ARGMAX` | on | `0` = restore full-logits greedy verify (default reads only per-row argmax from the GPU) |
| `LMX_MTP_STATS` | off | `1` = per-phase native-MTP timing stats |
| `LMX_LCNU` | off | Experimental LCNU expert residency priority; not recommended yet |
| `LMX_LCNU_SCALE` | `64.0` | LCNU probability scale (when `LMX_LCNU=1`) |
| `LMX_IDX_DP4A` | off (`1` in `256k-zs`) | `1` = INT8 DP4A (`dotPacked4x8EXT`) QSA indexer scoring |
| `LMX_MOE_DP4A` | off (`1` in `256k-zs`) | `1` = INT8 DP4A IQ3_S MoE kernels (`moen_gu_dp4a` / `moen_down_dp4a`) |
| `LMX_ZS_NOGUARD` | off (`1` in `256k-zs`) | `1` = omit ZS VRAM guard snapshots (+51 expert slots; API replays via `again()`) |
| `LMX_MTP_SLOTS` | `0` | Opt-in dedicated GPU expert slots for `blk.40` MTP head (useful on 8 GB+ GPUs) |
| `LMX_MEM_GUARD` | `1` | Linux `MemAvailable`/RSS watchdog (`0` disables; `LMX_MEM_GUARD_MIN_AVAIL_MB`, `LMX_MEM_GUARD_MAX_MB`) |

</details>

<details>
  <summary><strong>Benchmarks</strong></summary>

  <br />

```bash
# OpenCode-shaped request with a long prompt pad
PORT=8789 python3 scripts/bench_opencode.py real \
  --pad-file /path/to/pad.txt --max-tokens 128 --count 2 --out result.json

# Short uniform probes, prefill, or file-based runs
PORT=8789 python3 scripts/bench.py bench --mode short --count 3
PORT=8789 python3 scripts/bench.py bench --mode file --file /path/to/pad.txt --count 2
PORT=8789 python3 scripts/bench_api.py
```

The scripts are stdlib-only Python 3.

</details>

<details>
  <summary><strong>Architecture &amp; Engineering Notes</strong></summary>

  <br />

```text
engine/
  build.rs             Parallel mtime-cached glslang shader compiler
  src/
    config.rs          Profile presets (512k/256k/256k-zs) & cached OnceLock env flags
    cli_bench.rs       CLI benchmark/diagnostic subcommands
    gmodel/            mod, config, state, layers, kv, indexer, cache, moe, zs, mtp, turbo, tests
    gpu.rs             Vulkan 1.3 device, memory arena, compute pipelines
    runtime/           mod, gpu_state, turn, out, tool_parse
    posix.rs           Linux OOM guard (oom_score_adj=1000 + MemAvailable/RSS watchdog)
    tokenizer.rs       GGUF tokenizer + chat templates (Qwen4, Qwen3, Harmony, ...)
    kq.rs, kernels.rs, quant.rs, simd.rs   quantization + CPU/GPU kernels
    main.rs            CLI: api, generate, inspect, tokenize, download, ...
  shaders/             GLSL compute shaders (Vulkan 1.3, incl. iq3s_dp4a & moe_fin_late)
scripts/               Headless launcher, model downloader, benchmark tools
docs/                  Engineering log and dated research notes
```

See [`docs/notes-headless.md`](docs/notes-headless.md) for the long-context/Qwen4 engineering log and [`docs/research/`](docs/research/) for dated investigations of llama.cpp, Strata, Qwen4 forks, and MoE caching ideas.

</details>

<br />

<p align="center">
  <sub>MIT License &middot; Derived from LocalMaxxer (MIT) &middot; Original notice preserved in <a href="LICENSE"><code>LICENSE</code></a>. Tierfall is focused on Qwen4-35B-A3B.</sub>
</p>

<p align="center">
  <img src="assets/footer.svg" width="100%" alt="Tierfall — MIT License" />
</p>
