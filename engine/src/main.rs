mod cli_bench;
mod api;
mod catalog;
mod config;
mod turbo;
mod fetch;
mod gguf;
mod gmodel;
mod gpu;
mod hw;
mod ipc;
mod iq1grid;
#[cfg(test)]
mod iq1_tests;
#[cfg(test)]
mod q4kg_tests;
#[cfg(test)]
mod idx_dp4a_tests;
#[cfg(test)]
mod moe_dp4a_tests;
#[cfg(test)]
mod kblk_soa_tests;
#[cfg(test)]
mod topk_gpu_tests;
mod iqgrid;
mod kq;
mod json;
mod kernels;
mod model;
mod ngpool;
#[cfg(target_arch = "aarch64")]
mod neon;
mod pool;
mod quant;
mod runtime;
mod simd;
mod tokenizer;
mod telemetry;
mod tuner;
#[cfg(windows)]
#[path = "win32.rs"]
mod os;
#[cfg(not(windows))]
#[path = "posix.rs"]
mod os;

use json::Json;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const VERSION: &str = env!("CARGO_PKG_VERSION");

struct LoadedModel {
    id: String,
    variant: Option<String>,
    context: usize,
    turbo: bool,
    engine: Arc<runtime::Engine>,
}

pub fn compute_threads() -> usize {
    if let Some(n) = std::env::var("LMX_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.max(1);
    }
    let n = os::cpu_topology().map(|t| t.perf_cores as usize).unwrap_or(4).max(1);
    if std::env::var("LMX_ALLCORES").is_ok() {
        return n;
    }
    if n >= 6 {
        if cfg!(target_os = "linux") { n - 1 } else { n - 2 }
    } else if n >= 3 {
        n - 1
    } else {
        n
    }
}

struct State {
    hw: Option<hw::HwReport>,
    gens: HashMap<String, Arc<AtomicBool>>,
    model: Option<LoadedModel>,
    last_activity: Instant,
    idle_unload_secs: u64,
}

impl Default for State {
    fn default() -> Self {
        State {
            hw: None,
            gens: HashMap::new(),
            model: None,
            last_activity: Instant::now(),
            idle_unload_secs: 0,
        }
    }
}

type Shared = Arc<Mutex<State>>;

fn lock(s: &Shared) -> std::sync::MutexGuard<'_, State> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

fn ensure_hw(state: &Shared) -> hw::HwReport {
    if let Some(h) = lock(state).hw.clone() {
        return h;
    }
    let h = hw::probe();
    lock(state).hw = Some(h.clone());
    h
}

fn unload(s: &mut State) -> bool {
    for flag in s.gens.values() {
        flag.store(true, Ordering::Relaxed);
    }
    let had = s.model.take().is_some();
    if had {
        crate::telemetry::set_unloaded();
    }
    had
}

const DEFAULT_CONTEXT: usize = 32768;

fn load(state: &Shared, id: &str, context: usize, variant: Option<&str>, turbo: bool) -> Result<(), String> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    if lock(state).model.as_ref().map(|m| m.id == id && m.context == context && m.turbo == turbo && variant.map(|v| runtime::variant_for(id, v) == m.variant).unwrap_or(true)).unwrap_or(false) {
        return Ok(());
    }
    unload(&mut lock(state));
    let prefer = {
        let h = ensure_hw(state);
        let b = tuner::Budget::from(&h, None);
        variant.map(|v| v.to_string()).or_else(|| catalog::MODELS.iter().find(|m| m.id == id).and_then(|m| tuner::best_plan(m, &b)).map(|p| p.pack_id.to_string()))
    };
    let (engine, used) = runtime::load(id, compute_threads(), context, prefer.as_deref(), turbo)?;
    let engine = Arc::new(engine);
    let weak = Arc::downgrade(&engine);
    if !cfg!(target_os = "macos") {
        runtime::start_ram_warm(&engine);
    }
    runtime::WARMING.store(true, Ordering::Relaxed);
    std::thread::spawn(move || runtime::warm(weak));
    let mut s = lock(state);
    s.model = Some(LoadedModel { id: id.to_string(), variant: used, context, turbo, engine });
    s.last_activity = Instant::now();
    Ok(())
}

fn spawn_idle_watch(state: Shared) {
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(2));
        let mut s = lock(&state);
        let limit = s.idle_unload_secs;
        if limit > 0 && s.model.is_some() && s.gens.is_empty() && s.last_activity.elapsed() >= Duration::from_secs(limit) {
            unload(&mut s);
            ipc::log("info", "model unloaded after idle timeout");
        }
    });
}


fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg_f = |i: usize| args.get(i).and_then(|s| s.parse::<f64>().ok());
    match args.first().map(String::as_str) {
        None | Some("--help") | Some("-h") => {
            eprintln!("usage: tierfall-engine <api|probe|bench|simulate|inspect|meta|tokenize|chat-ids|tensor-stats|download|generate|template|bench-experts|dq-cmp|gpu-mv|--version>");
            std::process::exit(if args.is_empty() { 2 } else { 0 });
        }
        Some("api") => {
            os::install_oom_guard();
            let mut port: u16 = std::env::var("LMX_API_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8787);
            let mut model = std::env::var("LMX_API_MODEL").ok().filter(|s| !s.is_empty());
            let mut context: Option<usize> = None;
            let mut idle: u64 = std::env::var("LMX_API_IDLE_MINS").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
            let mut variant: Option<String> = std::env::var("LMX_API_VARIANT").ok().filter(|s| !s.is_empty());
            let mut profile: Option<config::Profile> = match std::env::var("TIERFALL_PROFILE").or_else(|_| std::env::var("PROFILE")) {
                Ok(v) if !v.trim().is_empty() => match config::Profile::parse(&v) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(2);
                    }
                },
                _ => None,
            };
            let mut it = args.iter().skip(1);
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--port" => port = it.next().and_then(|v| v.parse().ok()).unwrap_or(port),
                    "--model" => model = it.next().cloned().filter(|s| !s.is_empty()),
                    "--variant" => variant = it.next().cloned().filter(|s| !s.is_empty()),
                    "--context" => context = it.next().and_then(|v| v.parse().ok()).map(|c: usize| c.clamp(2048, 1 << 20)),
                    "--idle-mins" => idle = it.next().and_then(|v| v.parse().ok()).unwrap_or(idle),
                    "--profile" => {
                        let Some(val) = it.next() else {
                            eprintln!("error: --profile requires a value (512k | 256k | 256k-zs)");
                            std::process::exit(2);
                        };
                        match config::Profile::parse(val) {
                            Ok(p) => profile = Some(p),
                            Err(e) => {
                                eprintln!("error: {e}");
                                std::process::exit(2);
                            }
                        }
                    }
                    other => {
                        eprintln!("usage: tierfall-engine api [--port 8789] [--model <id>] [--variant <dir>] [--context N] [--idle-mins 15] [--profile 512k|256k|256k-zs] (unknown '{other}')");
                        std::process::exit(2);
                    }
                }
            }
            if let Some(p) = profile {
                p.apply_env_defaults();
            }
            let context = context.or_else(|| profile.map(|p| p.default_context())).unwrap_or(DEFAULT_CONTEXT);
            api::run(port, model.as_deref(), context, idle.saturating_mul(60), variant.as_deref());
        }
        Some("probe") => {            let h = hw::probe();
            println!("{}", Json::obj().set("hw", h.to_json()).set("plan", tuner::recommend(&h, None)));
        }
        Some("bench") => {
            os::disable_power_throttling();
            let h = hw::probe();
            let b = hw::bench(&h, |stage, _| eprintln!("[bench] {stage}"));
            println!("{}", Json::obj().set("hw", h.to_json()).set("bench", b.to_json()).set("plan", tuner::recommend(&h, Some(&b))));
        }
        Some("simulate") => match (arg_f(1), arg_f(2), arg_f(3), arg_f(4)) {
            (Some(v), Some(r), Some(g), Some(rb)) => print!("{}", tuner::simulate(v, r, g, rb, arg_f(5).unwrap_or(12.0))),
            _ => {
                eprintln!("usage: tierfall-engine simulate <usable_vram_gib> <ram_gib> <gpu_bw_gbs> <ram_bw_gbs> [pcie_gbs]");
                std::process::exit(2);
            }
        },
        Some("inspect") => match args.get(1) {
            Some(p) => match gguf::Model::open(p) {
                Ok(m) => print!("{}", gguf::describe(&m)),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            },
            None => {
                eprintln!("usage: tierfall-engine inspect <model.gguf | any shard>");
                std::process::exit(2);
            }
        },
        Some("meta") => match (args.get(1), args.get(2)) {
            (Some(p), Some(key)) => match gguf::Gguf::open(p) {
                Ok(g) => match g.get(key) {
                    Some(gguf::Value::Str(s)) => println!("{s}"),
                    Some(v) => println!("{}", v.brief()),
                    None => {
                        eprintln!("no key '{key}'");
                        std::process::exit(1);
                    }
                },
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            },
            _ => {
                eprintln!("usage: tierfall-engine meta <file.gguf> <key>");
                std::process::exit(2);
            }
        },
        Some(cmd @ ("tokenize" | "chat-ids")) => {
            let (Some(p), Some(text)) = (args.get(1), args.get(if cmd == "tokenize" { 2 } else { 3 })) else {
                eprintln!("usage: tierfall-engine tokenize <file.gguf> <text> | chat-ids <file.gguf> <effort> <message>");
                std::process::exit(2);
            };
            let t0 = std::time::Instant::now();
            let tok = match gguf::Gguf::open(p).and_then(|g| tokenizer::Tokenizer::from_gguf(&g)) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            eprintln!("vocab {} tokens loaded in {:.0} ms", tok.vocab_size(), t0.elapsed().as_secs_f64() * 1000.0);
            let ids = if cmd == "tokenize" {
                tok.encode(text)
            } else {
                let effort = args.get(2).and_then(|e| tokenizer::Effort::parse(e)).unwrap_or(tokenizer::Effort::High);
                let msgs = [tokenizer::ChatMessage::new("user", text.clone())];
                match tokenizer::chat_prompt(&tok, &msgs, effort) {
                    Ok(ids) => ids,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                }
            };
            for id in &ids {
                println!("{id:>6} {:?}", tok.decode(&[*id]));
            }
            eprintln!("{} tokens; round-trip {}", ids.len(), if cmd == "tokenize" && tok.decode(&ids) == *text { "exact" } else if cmd == "tokenize" { "MISMATCH" } else { "n/a" });
        }
        Some("tensor-stats") => {
            let Some(p) = args.get(1) else {
                eprintln!("usage: tierfall-engine tensor-stats <shard.gguf> [name filter]");
                std::process::exit(2);
            };
            let filter = args.get(2).map(String::as_str).unwrap_or("");
            let g = match gguf::Gguf::open(p) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            let mut ts: Vec<&gguf::TensorInfo> = g.tensors.iter().filter(|t| t.name.contains(filter)).collect();
            ts.sort_by_key(|t| t.offset);
            for t in ts {
                let (_, blk, bsz) = gguf::type_info(t.ggml_type).unwrap();
                let n_elems = (t.n_elements.min(4 << 20) / blk * blk) as usize;
                let n_bytes = (n_elems as u64 / blk * bsz) as usize;
                let start = g.data_offset + t.offset;
                if start + n_bytes as u64 > g.file_len {
                    println!("{:<44} {:<7} not downloaded yet", t.name, t.type_name());
                    continue;
                }
                let mut f = std::fs::File::open(&g.path).expect("open");
                use std::io::{Read, Seek, SeekFrom};
                let mut buf = vec![0u8; n_bytes];
                if f.seek(SeekFrom::Start(start)).and_then(|_| f.read_exact(&mut buf)).is_err() {
                    println!("{:<44} read failed", t.name);
                    continue;
                }
                let mut out = vec![0f32; n_elems];
                match quant::dequantize(t.ggml_type, &buf, n_elems, &mut out) {
                    Ok(()) => {
                        let s = quant::stats(&out);
                        println!(
                            "{:<44} {:<7} n={:<8} min={:>9.4} max={:>9.4} mean={:>9.5} std={:>8.5} nonfinite={}",
                            t.name, t.type_name(), s.n, s.min, s.max, s.mean, s.std, s.non_finite
                        );
                    }
                    Err(e) => println!("{:<44} {:<7} {e}", t.name, t.type_name()),
                }
            }
        }
        Some("download") => {
            let Some(p) = args.get(1) else {
                eprintln!("usage: tierfall-engine download <job.json>");
                std::process::exit(2);
            };
            if args.get(2).map(String::as_str) != Some("--own") && os::start_alone(&["download", p, "--own"]) {
                std::process::exit(0);
            }
            std::process::exit(fetch::run(std::path::Path::new(p)));
        }
        Some("generate") => {
            os::install_oom_guard();
            let (Some(p), Some(msg)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: tierfall-engine generate <first-shard.gguf> <message> [max_new_tokens] [xhigh|high|low|off]");
                std::process::exit(2);
            };
            if let Err(e) = cli_bench::generate_cli(p, msg, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(48), args.get(4).map(String::as_str).unwrap_or("off")) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("template") => match args.get(1).map(gguf::Gguf::open) {
            Some(Ok(g)) => {
                println!("{}", g.str("tokenizer.chat_template").unwrap_or("(no chat template)"));
                if let Ok(t) = tokenizer::Tokenizer::from_gguf(&g) {
                    for s in ["<tool_call>", "</tool_call>", "<tool_response>", "<think>", "<|im_start|>"] {
                        eprintln!("{s} -> {:?}", t.special(s));
                    }
                }
            }
            Some(Err(e)) => eprintln!("error: {e}"),
            None => eprintln!("usage: tierfall-engine template <gguf>"),
        },
        Some("bench-experts") => {
            let Some(p) = args.get(1) else {
                eprintln!("usage: tierfall-engine bench-experts <gguf>");
                std::process::exit(2);
            };
            if let Err(e) = cli_bench::bench_experts(p) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("dq-cmp") => {
            let (Some(a), Some(b), Some(name)) = (args.get(1), args.get(2), args.get(3)) else {
                eprintln!("usage: tierfall-engine dq-cmp <a.gguf> <b.gguf> <tensor name> [rows]");
                std::process::exit(2);
            };
            if let Err(e) = cli_bench::dq_cmp_cli(a, b, name, args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64)) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("gpu-mv") => {
            let (Some(p), Some(name)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: tierfall-engine gpu-mv <shard.gguf> <tensor name>");
                std::process::exit(2);
            };
            if let Err(e) = cli_bench::gpu_mv_cli(p, name, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1)) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }

        Some("--version") => println!("tierfall-engine {VERSION}"),
        Some(other) => {
            eprintln!("unknown command '{other}'. Use: api | probe | bench | simulate | generate | inspect | --version");
            std::process::exit(2);
        }
    }
}

