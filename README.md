<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Tierfall Engine — Rust + Vulkan Inference for Qwen4-35B-A3B" />
</p>

<p align="center">
  <sub>
    <a href="#topology">TOPOLOGY</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#zero-stall">ZERO-STALL</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#dp4a">DP4A</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#indexer">INDEXER</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#mtp">MTP</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#performance">PERFORMANCE</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#quick-start">QUICK START</a>&nbsp;&nbsp;&middot;&nbsp;&nbsp;<a href="#reference">REFERENCE</a>
  </sub>
</p>

<br />

<p align="center">
  <strong>A precision Rust + Vulkan 1.3 inference engine built to make 35B MoE models fly on desktop GPUs.</strong>
</p>

Tierfall runs **Qwen4-35B-A3B** (`qwen4exp` — 30 Gated DeltaNet + 10 QSA sparse-attention layers, native `blk.40` MTP head) across **252K–512K tokens** on a single **6–8 GB GPU**. Hot experts stay pinned in VRAM behind custom INT8 DP4A compute shaders, cold experts hide asynchronously behind AVX2 threads on the CPU, and long-context KV pages rest quietly in system RAM — served through a clean OpenAI-compatible HTTP API with zero CUDA, zero ROCm, and zero Python runtime.

> [!NOTE]
> **Milestone reached:** **55.2 tok/s warm decode at 252K context** on an **RTX 2060 6 GB** (`62.1 tok/s` at 36.5K, `68.9 tok/s` at 11.7K) with `--profile 256k-zs` — surpassing the 50 tok/s long-context target while staying bit-exact deterministic (`KL = 0.000e+00` against the synchronous baseline). Full 512K context remains one flag away via `--profile 512k`.

<br />

<a id="topology"></a>

### Memory &amp; Dual-Path Execution

**Half a million tokens never belonged inside 6 GB of VRAM — only the active working set does.**

Q8 KV pages live permanently in host RAM (`LMX_KV_HOST=1`). On every forward pass, dedicated Vulkan `kvc_copy` shaders pull only the narrow top-k working set into VRAM. Meanwhile, hot experts execute directly on the GPU behind usage-based hysteresis residency (**2,420 slots** on a clean RTX 2060 at 256K), while cold misses never drag megabytes of weights across PCIe (`LMX_STREAM=0`). Only the tiny activation vector crosses to parallel AVX2 threads on the CPU, and both partial sums converge seamlessly before the next layer begins.

<p align="center">
  <img src="assets/topology.svg" width="100%" alt="Tierfall — Host KV Gather and Dual-Path MoE Execution" />
</p>

<p align="center">
  <img src="assets/divider-cloud.svg" width="100%" alt="" />
</p>

<a id="zero-stall"></a>

### Zero-Stall CPU Experts &amp; Fused Epilogue

**Cold misses hide *behind* the GPU pipeline — never in front of it.**

In synchronous mode (`LMX_NOZS=1`, default in `512k` / `256k`), every layer pauses until its CPU experts return. Under `--profile 256k-zs`, the GPU submits the entire pass in one shot: it routes in `route1.comp`, writes the routing header and hidden state `m` straight into a **`HOST_CACHED` sysmem readback buffer (`zsm`)** (skipping `m` altogether whenever a token has zero misses), launches `wait2`, and keeps issuing subsequent layers while the CPU service thread resolves misses in parallel and posts partial results back through BAR.

Three surgical optimizations strip the handshake down to near-zero overhead:

- **`HOST_CACHED` `zsm` readback** — collapsed `wait2` stalls from **29.9 ms/verify → 0.17 ms/verify** (`4.4 µs` avg) by moving CPU-read routing headers and hidden activations off write-combining BAR memory.
- **Fused `route1 + sg` &amp; `moe_fin_late`** — folds the shared-expert gate dot product directly into `route1.comp` and combines `moe_fin` + `hc_late`/`hc_write` inside registers, erasing 80 dispatches, 40 barriers, and 40 `y` VRAM roundtrips per verify step.
- **Guard-free replay (`LMX_ZS_NOGUARD=1`)** — reclaims **~66 MiB of VRAM (+51 expert slots)** by letting the API loop safely replay rare late steps via `GpuState::again()`.

The zero-stall path is deterministic across runs, matches the synchronous engine bit-for-bit (`KL = 0.000e+00`), and recovers cleanly under forced doom-stress (`LMX_ZS_POLLS=1`: `2 redone`, `0` errors).

<p align="center">
  <img src="assets/zero-stall.svg" width="100%" alt="Tierfall — Zero-Stall CPU Experts" />
</p>

<br />

<a id="dp4a"></a>

### IQ3_S INT8 DP4A MoE Kernels

**Turn a bandwidth-starved dequant loop into packed hardware dot products.**

Profiling revealed that FP32-dequantized IQ3_S experts (`moen_gu_k8` / `moen_down_k8`) consumed **31% of total GPU time** while achieving only ~17.5% of the RTX 2060's GDDR6 peak bandwidth. Tierfall replaces both hot kernels with custom Vulkan 1.3 INT8 DP4A shaders (`moen_gu_dp4a.comp` / `moen_down_dp4a.comp`, shared helpers in `iq3s_dp4a.glsl`):

- **Carry-free SWAR sign negation** — because every byte of the 512-entry `IQ3S_GRID` codebook is strictly odd (`{1, 3, 5, 7, 9, 11, 13, 15}`), negating any signed lane reduces to `(g ^ (add1 * 255u)) + add1` with zero inter-byte carry across all 512 entries × 16 sign nibbles.
- **Hoisted 6-load super-blocks** — preloads `rh(d)`, `rb(sc)`, `rb(h)`, `rw(q01)`, `rw(q23)`, and `rw(sw)` once per sub-block (down from 15 scattered byte loads) before feeding `dotPacked4x8EXT(sq, xq)`.
- **Zero extra barriers** — `moen_gu_dp4a` overlaps `q8rows` activation quantization directly with `share1` ahead of the existing barrier, while `moen_down_dp4a` quantizes `hh` in-shader using coalesced 8-lane `subgroupShuffleXor` sweeps. Total barriers drop from **9 → 2**.
- **Proven accuracy** — verified across all shapes, `pc = 3, 4, 5, 8`, empty trailing items (`pc = 0`), zero-input sub-blocks, and SiLU/GeLU/OAI activations against both the CPU Q8_0 integer reference (`max rel < 1e-5` for `gu`, `< 2e-4` for `down`) and FP32 (`cos > 0.9999`).

Real-world payoff: **−4.62 ms/verify** on `p32.txt` (`33.90 → 29.28 ms/verify`), pushing `shared experts` microbench from `0.731 → 0.592 ms` with no loss in MTP acceptance.

<p align="center">
  <img src="assets/dp4a.svg" width="100%" alt="Tierfall — IQ3_S INT8 DP4A MoE Kernels" />
</p>

<br />

<a id="indexer"></a>

### Long-Context Indexer

**At quarter- to half-million-token horizons, memory layout decides everything.**

Two complementary optimizations eliminate the QSA sparse-attention scoring bottleneck while leaving the baseline path intact when disabled:

- **`LMX_KBLK_SOA=1`** transposes indexer K-blocks from strided AoS into contiguous Structure-of-Arrays (**~9× faster score pass** on 500K-scale microbench), turning fragmented pointer hops into a single coalesced sweep.
- **`LMX_IDX_DP4A=1`** pairs SoA layout with packed INT8 `dotPacked4x8EXT` scoring (`idx_prep_dp` + `idx_score*_q8dp_soa`), cutting long-context indexer time sharply with **`bit_eq=True`, `KL = 0.000e+00`** on parity tests.
- **`LMX_TOPK_COMPACT=1`** compacts surviving candidates exactly on the GPU with safe overflow fallback.

<p align="center">
  <img src="assets/indexer.svg" width="100%" alt="Tierfall — SoA Indexer and Top-K Compaction" />
</p>

<br />

<a id="mtp"></a>

### Speculative Decoding (Native MTP)

**Verify two future tokens in the time it takes to emit one.**

When a model carries Qwen4's native `blk.40` multi-token-prediction head, Tierfall attaches it automatically (zero extra config). On every cycle, the draft head steps ahead (`LMX_MTP_N=2` measured best — **2.17–2.27 tokens/verify**), and the 40-block target model verifies the bundle in parallel:

- **GPU `dmax` on both draft and verify** — greedy decoding with no bans reads a single `u32` argmax per row instead of pulling 248K logits across PCIe.
- **Resident RAM warming for `blk.40`** — `start_warm_after` keeps draft-head experts warm in OS page cache (`10,496 / 10,496` experts warmed in `1.0 s`).
- **Exact sampled decoding** — `temperature > 0` preserves the target distribution verbatim via residual rejection sampling.
- **Optional `LMX_MTP_SLOTS`** — dedicated GPU cache slots for `blk.40` (default `0` on 6 GB so main layers keep every slot; opt-in `48–64` for 8 GB+ GPUs).

<p align="center">
  <img src="assets/mtp.svg" width="100%" alt="Tierfall — Native blk.40 MTP Speculative Decoding" />
</p>

<p align="center">
  <img src="assets/divider-cloud.svg" width="100%" alt="" />
</p>

<a id="performance"></a>

### Measured Performance

**Clean end-to-end HTTP numbers from OpenCode-shaped requests on a 6 GB desktop card.**

Measured un-profiled (`LMX_PROF` unset) on **Ryzen 7 5700G (8C/16T AVX2), 30 GiB RAM (~25 GiB free), RTX 2060 6 GB (Vulkan 1.3)** with display routed through the AMD iGPU so the entire dGPU stays free. Model: `sc117-gsq-iq3_s` · profile: **`--profile 256k-zs`** (**2,420 expert slots**).

<p align="center">
  <img src="assets/telemetry.svg" width="100%" alt="Tierfall — Measured Decode and Prefill Throughput" />
</p>

| Context | Baseline | Warm decode (rep1 / rep2) | Cold prefill | Verify / Draft | MTP tok/ver | Hit rate | Gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **11.7K** (`p8k.txt`) | 51.6 tok/s | 69.3 / **68.9 tok/s** | ~265 tok/s | 27.98 / 4.32 ms | 2.27 | 94.7% | **+33.5%** |
| **36.5K** (`p32.txt`) | 52.2 tok/s | 64.4 / **62.1 tok/s** | ~279 tok/s | 29.86 / 4.26 ms | 2.17 | 94.9% | **+19.0%** |
| **252K** (`p256.txt`) | 42.8 tok/s | 34.6 / **55.2 tok/s** | ~215 tok/s | 34.09 / 6.46 ms | 2.27 | 95.4% | **+29.0%** |

At **252,368 prompt tokens**, warm decode generates 128 tokens in **2.49 s** (`TTFT 170.6 ms`, `forward 14.9 ms/tok`: GPU wait `10.8`, CPU experts `2.9`, fence `2.4`, host/other `1.2`, **`0` redone**). Native-MTP acceptance stays rock-solid at **2.27 tok/ver** (`71 accepted / 112 drafted = 63.4%`).

<details>
  <summary><strong>Optimization Journey (42.8 → 55.2 tok/s @ 252K)</strong></summary>

  <br />

| Milestone | Commit | Context | Rep1 / Warm tok/s | Verify ms | Draft ms | Slots | What changed |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline | `d320162` | 252K | 38.2 / 42.8 | 42.71 | 6.24 | 2,366 | Initial clean 252K run |
| 3.1 `zsm` Readback | `d828a55` | 36.5K | 55.2 / 52.6 | 35.57 | 5.45 | 2,368 | `HOST_CACHED` `zsm`, `wait2` `29.9 → 0.17 ms` |
| 3.2 `cb8` + `pc==0` | `be43cf9` | 36.5K | 52.1 / 51.8 | 36.99 | 4.47 | 2,367 | Hoisted `db`, early exit; rejected `dispatch_indirect` |
| 3.3 Fused epilogue | `02bc943` | 36.5K | 48.9 / 56.4 | 33.98 | 4.47 | 2,368 | `route1+sg` and `moe_fin_late` register fusion |
| 3.4 `dmax` + `NOGUARD` | `daad5f5` | 36.5K | 55.6 / 58.2 | 34.71 | 4.36 | 2,420 | GPU draft argmax + 51 reclaimed VRAM slots |
| 3.5 `IDX_DP4A=1` | — | 36.5K | 59.5 / 55.8 | 33.90 | 4.31 | 2,420 | INT8 DP4A indexer (`KL = 0.000e+00`) |
| 3.6 `MOE_DP4A=1` | `a98100d` | 36.5K | 61.5 / 59.7 | **29.28** | 4.42 | 2,420 | **−4.62 ms/ver** custom IQ3_S DP4A kernels |
| **Final `256k-zs`** | `89eca18` | **252K** | 34.6 / **55.2** | **34.09** | 6.46 | **2,420** | **+29.0% warm decode @ 252K, `KL = 0`** |

**Verification gate:** `cargo test --release` → **`134 passed; 0 failed; 6 ignored`**, `0 warnings` · `moe_dp4a_iq3s_matches_fp32_and_cpu_q8` → `ok` · `det1 vs det2` → `bit_eq=True` · `det1 vs nozs` → `bit_eq=True, KL=0.000e+00` · API doom-stress (`LMX_ZS_POLLS=1`) → `ok=true, 2 redone, 0 errors`.

</details>

<p align="center">
  <img src="assets/divider-cloud.svg" width="100%" alt="" />
</p>

<a id="quick-start"></a>

### Quick Start

Build once with Rust and `glslang` (`build.rs` compiles every SPIR-V shader in parallel with an mtime cache), place a Qwen4 variant under `$LMX_MODELS/qwen4-35b-a3b/<variant>/`, and launch with a single `--profile` flag.

```bash
# 1. Build (parallel mtime-cached shader compilation)
cd engine
TIERFALL_GLSLANG=/usr/bin/glslang cargo build --release

# 2. Launch headless OpenAI-compatible API (port 8789)
cd ..
./scripts/run-api.sh --profile 256k-zs   # fastest: 256K zero-stall + DP4A (55.2 tok/s @ 252K)
./scripts/run-api.sh --profile 256k      # 256K synchronous path + MTP
./scripts/run-api.sh --profile 512k      # 512K safe synchronous path
```

| Profile | Context | Mode | Key Preset Defaults |
|---|---:|---|---|
| **`256k-zs`** | 262,144 | Zero-Stall + MTP + DP4A | `LMX_NOZS=0`, `LMX_ZS_BAR=1`, `LMX_ZS_NOGUARD=1`, `LMX_ZS_BATCH=1`, `LMX_IDX_DP4A=1`, `LMX_MOE_DP4A=1`, `LMX_LATE_SHARE=0.2`, `LMX_DECAY=0.98`, `LMX_MARGIN_MB=120` |
| **`256k`** | 262,144 | Sync + MTP | `LMX_NOZS=1`, `LMX_MTP_API=1`, `LMX_MTP_N=2`, `LMX_KBLK_SOA=1`, `LMX_TOPK_COMPACT=1`, `LMX_MARGIN_MB=160` |
| **`512k`** | 524,288 | Safe Sync | `LMX_NOZS=1`, `LMX_KVC_BLOCKS=32768`, `LMX_MARGIN_MB=200` |

Explicit `LMX_*` environment variables always override `--profile` presets, and `TIERFALL_PROFILE` / `PROFILE` work as aliases for `--profile`.

> [!TIP]
> **Built-in Linux OOM protection:** on startup, `api` and `generate` invoke `os::install_oom_guard()`, pinning `/proc/self/oom_score_adj = 1000` and spawning a 500 ms `MemAvailable` / `VmRSS+VmSwap` watchdog (`LMX_MEM_GUARD=0` disables; defaults: min avail `2048 MiB`, max RSS+swap `24576 MiB`). If memory ever gets tight, only `tierfall-engine` exits cleanly (`137`) — never your desktop or editor.

Verify the endpoint with `curl`:

```bash
curl http://127.0.0.1:8789/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":16}'
```

Or connect coding agents such as **OpenCode** directly:

```jsonc
{
  "provider": {
    "tierfall": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8789/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4 35B-A3B (Tierfall)", "limit": { "context": 262144, "output": 16384 } }
      }
    }
  }
}
```

<br />

<a id="reference"></a>

### Reference

<details>
  <summary><strong>Requirements &amp; Hardware Portability</strong></summary>

  <br />

Tierfall contains **zero CUDA/ROCm code and zero GPU-model hardcoding** — everything runs on standard **Vulkan 1.3 + SPIR-V**. VRAM slot budgets, memory types (`HOST_CACHED` vs write-combining BAR), `waitf`/`wait2` poll timing, and kernel selection auto-calibrate at startup.

| Component | Specification |
|---|---|
| **GPU** | Vulkan 1.3, 6 GB VRAM minimum (8 GB+ recommended — RTX 3070 automatically gets ~4,000 slots and higher hit rates). Works on RTX 20/30/40/50, AMD RDNA2+, and Intel Arc; GPUs without `VK_KHR_shader_integer_dot_product` fall back cleanly to FP32 shaders (`g.dot8 = false`). |
| **RAM** | 16 GiB minimum for 64K; 32 GiB recommended for 252K–512K (keeps GGUF shards in page cache). |
| **Storage** | NVMe SSD recommended (Qwen4 IQ3_S shards total ~28 GB). |
| **Build** | Rust toolchain + `glslang` (16.x). |

</details>

<details>
  <summary><strong>Features (full summary)</strong></summary>

  <br />

- **Multi-architecture core** — built around `qwen4exp` (30 Gated DeltaNet + 10 QSA sparse-attention layers + native `blk.40` MTP), with reusable support for `qwen35moe`, `qwen3moe`, `lfm2moe`, `gpt-oss`, and `gemma4` (MLA, ShortConv, Hyper-Connections, PLE, 14 quantization formats from IQ1 to Q8_0).
- **Host-RAM KV cache** — Q8 KV pages live in system memory while `kvc_copy` pulls only active top-k pages into VRAM.
- **Hybrid VRAM/CPU MoE cache** — dynamic slot sizing, density-aware hysteresis residency (`LMX_DECAY`), startup warming via `expert-usage.bin`, and parallel AVX2 cold-expert execution.
- **Zero-stall overlap + fused epilogue** — `HOST_CACHED` `zsm`, `route1+sg`, `moe_fin_late`, optional guard-free replay (`LMX_ZS_NOGUARD=1`), deterministic and bit-exact (`KL = 0.000e+00`).
- **Custom INT8 DP4A kernels** — `moen_gu_dp4a`, `moen_down_dp4a` (carry-free SWAR IQ3_S sign negation, 6-load hoisting, 2 barriers), and `idx_score*_q8dp_soa`.
- **Native MTP speculative decoding** — auto-attached `blk.40`, GPU `dmax` argmax for draft &amp; verify, RAM warming, exact residual rejection sampling for `temperature > 0`, and opt-in `LMX_MTP_SLOTS` for 8 GB+ GPUs.
- **OpenAI-compatible headless API** — streaming/non-streaming chat completions, tool calls, `/v1/models`, `/stats`, idle-load control, and built-in Linux OOM protection.

</details>

<details>
  <summary><strong>Configuration Reference</strong></summary>

  <br />

All variables keep the `LMX_` prefix for compatibility with existing scripts and benchmark harnesses. Precedence: **CLI flags &gt; explicit `LMX_*` env &gt; `--profile` preset &gt; default**.

| Group | Variable | Default | Description |
|---|---|---|---|
| **Server** | `PORT` | `8789` | HTTP listen port (`run-api.sh`) |
| | `MODEL` / `VARIANT` | `qwen4-35b-a3b` / `sc117-gsq-iq3_s` | Model ID and variant folder under `$LMX_MODELS` |
| | `CTX` / `LMX_IDX_CTX` | `524288` (`262144` in `256k*`) | Context window and indexer scratch cap |
| | `LMX_MODELS` | auto-detected | Model root directory |
| **Memory** | `LMX_KV_HOST` | `1` | Store long-context Q8 KV pages in host RAM |
| | `LMX_MARGIN_MB` | `200` (`120` in `256k-zs`) | VRAM safety margin reserved during slot planning |
| | `LMX_KVC_BLOCKS` | `32768` (`16384` in `256k*`) | Paged KV table capacity |
| | `LMX_STREAM` | `0` | `0` = cold experts on CPU; `&gt;0` streams over PCIe |
| | `LMX_DECAY` | `0.995` (`0.98` in `256k-zs`) | Per-token residency decay (`0.9..=1.0`) |
| | `LMX_PREFILL_SWAPS` | `4` (`0.5` in `256k*`) | Expert swaps per prefill token |
| | `LMX_NESTED` / `LMX_LCNU` | off | Optional nested slot classes / LCNU priority |
| **Zero-Stall** | `LMX_NOZS` | `1` (`0` in `256k-zs`) | `0` enables zero-stall CPU-expert overlap |
| | `LMX_ZS_BAR` | off (`1` in `256k-zs`) | Place mailbox flags/headers/`y` in BAR |
| | `LMX_ZS_NOGUARD` | off (`1` in `256k-zs`) | Omit VRAM guard snapshots (+51 slots; API replays) |
| | `LMX_ZS_BATCH` | off (`1` in `256k-zs`) | Batched hit-expert dispatch (`share1` → `moen_*`) |
| | `LMX_LATE_SHARE` / `LMX_LAG` | `0.2` / `3` | Share of misses deferred to late queue &amp; layer lag |
| **Compute** | `LMX_MOE_DP4A` | off (`1` in `256k-zs`) | INT8 DP4A IQ3_S MoE kernels (`moen_*_dp4a`) |
| | `LMX_IDX_DP4A` | off (`1` in `256k-zs`) | INT8 DP4A QSA indexer scoring |
| | `LMX_KBLK_SOA` | off (`1` in `256k*`) | SoA layout for indexer K-blocks (~9× faster) |
| | `LMX_TOPK_COMPACT` | off (`1` in `256k*`) | Exact GPU top-k candidate compaction |
| | `LMX_MOE_CB8` / `LMX_MOE_CBK` / `LMX_MOE_M4` | on | Codebook &amp; `MAXPC=4` kernel specializations |
| **Spec Decode** | `LMX_MTP_API` | off (`1` in `256k*`) | Enable native `blk.40` MTP in API path |
| | `LMX_MTP` | auto | Path to GGUF containing `blk.40.*` (auto-attaches main GGUF) |
| | `LMX_MTP_N` | `2` | Draft depth (`1..=7`; `2` measured best) |
| | `LMX_MTP_SLOTS` | `0` | Dedicated GPU slots for `blk.40` (opt-in for 8 GB+) |
| | `LMX_VERIFY_ARGMAX` | on | `0` restores full-logits greedy verify/draft scan |
| | `LMX_NOTURBO` / `LMX_DRAFTER` / `LMX_DVOCAB` | auto | Turbo drafter controls (skipped when MTP active) |
| **Safety &amp; Diag** | `LMX_MEM_GUARD` | `1` | Linux `MemAvailable`/RSS watchdog (`0` disables) |
| | `LMX_MEM_GUARD_MIN_AVAIL_MB` | `2048` | Exit cleanly (`137`) if `MemAvailable` drops below |
| | `LMX_MEM_GUARD_MAX_MB` | `24576` | Exit cleanly (`137`) if `VmRSS+VmSwap` exceeds |
| | `LMX_MTP_STATS` / `LMX_PROF` | off | Per-phase MTP timing / Vulkan timestamp profiling |

</details>

<details>
  <summary><strong>Verification &amp; Benchmarks</strong></summary>

  <br />

```bash
# Full unit suite (0 warnings, 0 failures)
cargo test --release --manifest-path engine/Cargo.toml

# GPU shader accuracy suite (serialize with flock on shared hosts)
flock /tmp/opencode/gpu.lock -c \
  "cargo test --release --manifest-path engine/Cargo.toml moe_dp4a -- --ignored --nocapture"

# OpenCode-shaped HTTP benchmark
PORT=8789 python3 scripts/bench_opencode.py real \
  --pad-file /path/to/pad.txt --max-tokens 128 --count 2 --out result.json
```

</details>

<details>
  <summary><strong>Architecture Layout</strong></summary>

  <br />

```text
engine/
  build.rs             Parallel mtime-cached glslang SPIR-V compiler
  src/
    config.rs          Profile presets (512k / 256k / 256k-zs) & OnceLock env flags
    cli_bench.rs       CLI benchmark & diagnostic subcommands
    gmodel/            mod, config, state, layers, kv, indexer, cache, moe, zs, mtp, turbo, tests
    gpu.rs             Vulkan 1.3 device, memory arena, compute pipelines
    runtime/           mod, gpu_state, turn, out, tool_parse
    posix.rs           Linux OOM guard (oom_score_adj=1000 + MemAvailable/RSS watchdog)
    tokenizer.rs       GGUF tokenizer + chat templates (Qwen4, Qwen3, Harmony, ...)
    kq.rs, kernels.rs, quant.rs, simd.rs   quantization & AVX2/NEON CPU kernels
    moe_dp4a_tests.rs  IQ3_S DP4A shader accuracy tests (vs CPU Q8_0 & FP32)
    main.rs            CLI: api, generate, inspect, tokenize, download, ...
  shaders/             Vulkan 1.3 GLSL compute shaders (incl. iq3s_dp4a, moen_*_dp4a, moe_fin_late)
assets/                Obsidian/emerald technical SVGs (hero, topology, zero-stall, dp4a, indexer, mtp, telemetry)
scripts/               Headless launcher, model downloader, benchmark harnesses
docs/                  Engineering log and dated research notes
```

See [`docs/notes-headless.md`](docs/notes-headless.md) for the long-context engineering log and [`docs/research/`](docs/research/) for dated investigations.

</details>

<br />

<p align="center">
  <sub>MIT License &middot; Derived from LocalMaxxer (MIT) &middot; Original notice preserved in <a href="LICENSE"><code>LICENSE</code></a>. Tierfall is focused on Qwen4-35B-A3B.</sub>
</p>

<p align="center">
  <img src="assets/footer.svg" width="100%" alt="Tierfall — MIT License" />
</p>
