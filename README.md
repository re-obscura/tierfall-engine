# Tierfall Engine

**A Rust + Vulkan inference engine built around Qwen4-35B-A3B on desktop GPUs.**

Tierfall runs Qwen4-35B-A3B with a 512K-token context on a 6–8 GB GPU by keeping hot experts and attention metadata in VRAM, streaming cold experts on the CPU in parallel, and storing the long-context KV cache in host RAM. It exposes an OpenAI-compatible HTTP API for coding agents such as OpenCode.

> **Status:** experimental research engine, actively tuned for Qwen4-35B-A3B on RTX 2060/3070-class hardware. The current target — **50 tok/s decode at 384–512K context on RTX 3070 8 GB** — is not reached yet (see [Performance](#performance)).

## Features

- **Qwen4-35B-A3B (`qwen4exp`)** — 40 blocks (30 Gated DeltaNet + 10 QSA full-attention layers), native `blk.40` MTP head support.
- **Host-RAM KV cache** — Q8 KV pages live in system memory; GPU gathers the small working set with dedicated Vulkan compute shaders, allowing **512K context on 6 GB VRAM**.
- **Expert cache in VRAM** — per-layer hot-expert slots sized to available VRAM, with usage-based residency, hysteresis, and parallel CPU execution for cold experts.
- **Native MTP speculative decoding** — `LMX_MTP_API=1` uses the model's built-in multi-token-prediction head, including sampled decoding for `temperature > 0` with residual rejection sampling.
- **Long-context indexer optimizations** — `LMX_KBLK_SOA=1` transposes indexer K-blocks to SoA (~9× faster score on 500K-scale microbench); `LMX_TOPK_COMPACT=1` uses exact top-k compaction with overflow fallback.
- **Engine tuning** — paged KV cache, `kvc_copy` kernels, batched prefill, fused MoE paths, and env-gated knobs for every experiment (old behavior remains byte-identical with flags off).
- **OpenAI-compatible headless API** — streaming/non-streaming chat completions, tool calls, `/v1/models`, `/stats`, and an idle-load control; no Electron/GUI dependency.
- **Rust + Vulkan only** — no CUDA, no ROCm, no Python runtime.

## Performance

Measured on the development box: **Ryzen 7 5700G (8C/16T, AVX2), 30 GiB RAM, RTX 2060 6 GB (Vulkan)**, Qwen4-35B-A3B `sc117-gsq-iq3_s`, `CTX=524288`, `LMX_KV_HOST=1`, native MTP head (`LMX_MTP_API=1 LMX_MTP_N=1`) with `LMX_TOPK_COMPACT=1 LMX_KBLK_SOA=1`:

| Context | Warm decode | Cold prefill | Notes |
|---:|---:|---:|---|
| 12.7K | ~41–44 tok/s | ~215–230 tok/s | 128-token completions |
| 37.5K | ~34–40 tok/s | ~230–255 tok/s | 2 000+ expert slots in VRAM |

These are end-to-end HTTP numbers from OpenCode-shaped requests on a 6 GB card; run-to-run variance is a few tok/s. The repository contains the full benchmark harness in [`scripts/bench_opencode.py`](scripts/bench_opencode.py).

## Requirements

- **GPU:** Vulkan 1.3, 6 GB VRAM minimum; 8 GB recommended.
- **RAM:** 16 GiB minimum for 64K; 32 GiB recommended for long context.
- **Storage:** NVMe SSD for model files (Qwen4 IQ3_S is ~18–30 GB).
- **Build:** Rust toolchain and `glslang` (16.x) to compile the compute shaders.

## Quick Start

```bash
# 1. Build
cd engine
LMX_GLSLANG=/usr/bin/glslang cargo build --release

# 2. Put a model variant under $LMX_MODELS/qwen4-35b-a3b/<variant>/
#    Default variant: sc117-gsq-iq3_s
#    Example download script: ./scripts/download-model.sh (UD-IQ4_XS; set VARIANT=sc117-ud-iq4_xs)

# 3. Run the headless API (default: port 8789, context 524288)
cd ..
LMX_MODELS="$HOME/.local/share/tierfall/models" ./scripts/run-api.sh
```

If your models still live under the legacy `~/.local/share/LocalMaxxer/models` folder, `run-api.sh` falls back to it automatically.

```bash
curl http://127.0.0.1:8789/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":16}'
```

### OpenCode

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

## Configuration

All environment variables keep the `LMX_` prefix for compatibility with existing scripts and the benchmark harness.

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8789` | HTTP listen port (`run-api.sh`) |
| `MODEL` | `qwen4-35b-a3b` | Model id |
| `VARIANT` | `sc117-gsq-iq3_s` | Variant directory under `$LMX_MODELS/qwen4-35b-a3b/` |
| `CTX` | `524288` | Context window |
| `LMX_MODELS` | `~/.local/share/tierfall/models` | Model root directory |
| `LMX_KV_HOST` | `1` in `run-api.sh` | Keep long-context KV in host RAM |
| `LMX_MARGIN_MB` | `200` | VRAM safety margin (tuned `120` on RTX 2060 for more expert slots) |
| `LMX_KVC_BLOCKS` | `32768` | KV page table capacity (tuned `16384` with the 120 MB margin) |
| `LMX_IDX_CTX` | `524288` | Indexer/scratch token cap (lower for ≤131072 contexts to free VRAM) |
| `LMX_STREAM` | `0` | `0` = cold experts on CPU; >0 streams experts over PCIe (slow) |
| `LMX_MTP_API` | off | `1` = use the model's native MTP head for speculation |
| `LMX_MTP` | unset | Path to the main GGUF that contains `blk.40.*` MTP tensors |
| `LMX_MTP_N` | `2` | MTP draft depth; `1` measured best on long context |
| `LMX_TOPK_COMPACT` | off | `1` = exact compact top-k on GPU |
| `LMX_KBLK_SOA` | off | `1` = SoA K-block layout for the QSA indexer |
| `LMX_DRAFTER` | auto | Turbo drafter directory (`turbo-universal`, `turbo-dari`, `turbo`) |
| `LMX_DVOCAB` | target vocab | Drafter head rows (`248320` for full-vocab Qwen4) |
| `LMX_LCNU` | off | Experimental LCNU expert residency priority; not recommended yet |
| `LMX_LCNU_SCALE` | `64.0` | LCNU probability scale (when `LMX_LCNU=1`) |

## Benchmarks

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

## Architecture

```
engine/
  src/
    gmodel.rs        GPU model, KV cache, expert slots, MTP, sampling, QSA indexer
    gpu.rs           Vulkan device, memory arena, compute pipelines
    runtime.rs       API request loop, prompt building, sampling/spec decode
    tokenizer.rs     GGUF tokenizer + chat templates (Qwen4, Qwen3, Harmony, ...)
    kq.rs, kernels.rs, quant.rs, simd.rs   quantization + CPU/GPU kernels
    main.rs          CLI: api, generate, inspect, tokenize, download, ...
  shaders/           GLSL compute shaders (Vulkan 1.3)
scripts/             Headless launcher, model downloader, benchmark tools
docs/                Engineering log and dated research notes
```

See [`docs/notes-headless.md`](docs/notes-headless.md) for the long-context/Qwen4 engineering log and [`docs/research/`](docs/research/) for dated investigations of llama.cpp, Strata, Qwen4 forks, and MoE caching ideas.

## License

MIT. Tierfall is derived from LocalMaxxer (MIT) and earlier fork work; the original copyright notice is preserved in [`LICENSE`](LICENSE). Tierfall is focused on Qwen4-35B-A3B.
