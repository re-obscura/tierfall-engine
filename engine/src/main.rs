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

fn gpu_mv_cli(path: &str, name: &str, nb: usize) -> Result<(), String> {
    let gm = gguf::Model::open(path)?;
    let (shard, t) = gm.tensors().find(|(_, t)| t.name == name).ok_or(format!("no tensor {name}"))?;
    let map = os::MappedFile::open(&shard.path)?;
    let start = (shard.data_offset + t.offset) as usize;
    let data = &map.bytes()[start..start + t.n_bytes as usize];
    let (_, blk, bsz) = gguf::type_info(t.ggml_type).unwrap();
    let cols = t.dims[0] as usize;
    let rows = (t.n_elements / t.dims[0]) as usize;
    let row_bytes = (t.dims[0] / blk * bsz) as usize;
    let hwr = hw::probe();
    let gidx = hwr.primary_gpu().map(|g| g.index).ok_or("no GPU")?;
    let mut g = gpu::Gpu::new(gidx)?;
    let t0 = std::time::Instant::now();
    let w = gpu::upload_weight(&mut g, t.ggml_type, rows, cols, row_bytes, data)?;
    eprintln!("{} on {}: {} x {} {} uploaded in {:.2}s", name, g.name, rows, cols, t.type_name(), t0.elapsed().as_secs_f64());
    let nb = nb.max(1);
    let xall: Vec<f32> = (0..cols * nb).map(|i| ((i as f32 * 0.7713).sin() * 0.5) + ((i % 7) as f32 - 3.0) * 0.05 + (i / cols) as f32 * 0.01).collect();
    let xb: Vec<u8> = xall.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (xa, xbuf) = g.buffer((cols * nb * 4) as u64)?;
    g.upload(xbuf, 0, &xb)?;
    let (ya, ybuf) = g.buffer((rows * nb * 4) as u64)?;
    if nb == 1 { gpu::mv(&mut g, &w, xa, ya, 0, rows, false, 1.0); } else { gpu::mm(&mut g, &w, xa, ya, nb, cols); }
    g.submit_wait()?;
    let yall = g.download_f32(ybuf, 0, rows * nb)?;
    for tk in 1..nb {
        let x = &xall[tk * cols..(tk + 1) * cols];
        let y = &yall[tk * rows..(tk + 1) * rows];
        let mut scratch = vec![0f32; cols];
        let (mut md, mut mr) = (0f64, 0f64);
        for r in 0..rows {
            quant::dequantize(t.ggml_type, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut scratch)?;
            let refv: f64 = scratch.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum();
            md = md.max((refv - y[r] as f64).abs());
            mr = mr.max(refv.abs());
        }
        if tk == 1 || tk == nb - 1 { eprintln!("batch item {tk}: max |gpu - cpu| = {md:.3e} (relative {:.2e})", md / mr.max(1e-30)); }
    }
    let x = &xall[..cols];
    let y = &yall[..rows];
    let mut scratch = vec![0f32; cols];
    let (mut maxdiff, mut maxref) = (0f64, 0f64);
    for r in 0..rows {
        quant::dequantize(t.ggml_type, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut scratch)?;
        let refv: f64 = scratch.iter().zip(x.iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
        maxdiff = maxdiff.max((refv - y[r] as f64).abs());
        maxref = maxref.max(refv.abs());
    }
    eprintln!("max |gpu - cpu| = {maxdiff:.3e} (largest output {maxref:.3e}, relative {:.2e})", maxdiff / maxref.max(1e-30));
    let reps = 30;
    let t1 = std::time::Instant::now();
    for _ in 0..reps {
        if nb == 1 {
            gpu::mv(&mut g, &w, xa, ya, 0, rows, false, 1.0);
        } else {
            gpu::mm(&mut g, &w, xa, ya, nb, cols);
        }
        g.barrier();
    }
    g.submit_wait()?;
    let secs = t1.elapsed().as_secs_f64();
    let bytes = match w.kind {
        "mv_q8" => rows * cols + rows * (cols / 32) * 4,
        "mv_bf16" => rows * cols * 2,
        "mv_q4k" | "mv_q5k" | "mv_iq4xs" => rows * row_bytes,
        _ => rows * cols * 4,
    } as f64;
    eprintln!("{} per matvec ({:.1} MB) -> {:.0} GB/s effective", format!("{:.3} ms", secs * 1000.0 / reps as f64), bytes / 1e6, bytes * reps as f64 / secs / 1e9);
    Ok(())
}

fn generate_cli(path: &str, msg: &str, max_new: usize, effort: &str) -> Result<(), String> {
    use std::io::Write;
    let _perf = os::perf_hold();
    let threads = compute_threads();
    pool::init(threads);
    let t_load = std::time::Instant::now();
    let tok = tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(path)?)?;
    let mut base_model = model::Model::load(std::path::Path::new(path), threads)?;
    if let Ok(p) = std::env::var("LMX_MTP") {
        let n = base_model.attach(std::path::Path::new(&p))?;
        eprintln!("attached {n} MTP tensors");
    }
    let model = std::sync::Arc::new(base_model);
    let mtp_probe = std::cell::Cell::new((None::<u32>, 0u64, 0u64));
    eprintln!("model mapped in {:.1}s ({} layers, {} experts, {} threads)", t_load.elapsed().as_secs_f64(), model.cfg.n_layer, model.cfg.n_expert, model.threads);
    if let Ok(v) = std::env::var("LMX_EXPBENCH") {
        let (ntok, nexp): (usize, usize) = match v.split_once('x') { Some((a, b)) => (a.parse().unwrap_or(8), b.parse().unwrap_or(14)), None => (8, 14) };
        let (h, ne, nl) = (model.cfg.hidden, model.cfg.n_expert, model.cfg.n_layer);
        let step = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };
        let mut seed = 12345u64;
        let ms: Vec<f32> = (0..ntok * h).map(|_| (step(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
        let mut plan: Vec<(usize, Vec<(usize, Vec<(usize, f32)>)>)> = Vec::new();
        seed = 777;
        for it in 0..80 {
            let l = it % nl;
            let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            while groups.len() < nexp {
                let e = (step(&mut seed) as usize) % ne;
                if groups.iter().any(|g| g.0 == e) {
                    continue;
                }
                let k = match std::env::var("LMX_EXPBENCH_K").ok().and_then(|v| v.parse::<usize>().ok()) {
                    Some(k) => k.clamp(1, ntok),
                    None => 1 + (step(&mut seed) as usize) % ntok.min(2),
                };
                groups.push((e, (0..k).map(|j| ((e + j) % ntok, 0.1)).collect()));
            }
            groups.sort_by_key(|g| g.0);
            plan.push((l, groups));
        }
        let tys: Vec<String> = [0usize, 1, 20, 39].iter().map(|&l| ["gate", "up", "down"].iter().map(|k| model.weights().find(|(n, _)| **n == format!("blk.{l}.ffn_{k}_exps.weight")).map(|(_, w)| w.ty.to_string()).unwrap_or_default()).collect::<Vec<_>>().join("/")).collect();
        eprintln!("expert types gate/up/down at layers 0,1,20,39: {:?}", tys);
        let pool = pool::get();
        for pass in 0..3 {
            let (mut secs, mut rsecs, mut bytes, mut hash) = (0f64, 0f64, 0usize, 0xcbf29ce484222325u64);
            for (l, groups) in &plan {
                let parts: Vec<&[u8]> = groups.iter().flat_map(|g| model.expert_bytes(*l, g.0)).collect();
                bytes += parts.iter().map(|p| p.len()).sum::<usize>();
                let t = std::time::Instant::now();
                let y = model.experts_batch(*l, &ms, ntok, groups);
                secs += t.elapsed().as_secs_f64();
                for &v in &y {
                    hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
                std::hint::black_box(y);
                let chunks: Vec<&[u8]> = parts.iter().flat_map(|p| p.chunks(64 * 1024)).collect();
                let sink = std::sync::atomic::AtomicU64::new(0);
                let t = std::time::Instant::now();
                pool.run(chunks.len(), |i| {
                    let c = chunks[i];
                    let mut acc = 0u64;
                    let mut o = 0;
                    while o + 8 <= c.len() {
                        acc = acc.wrapping_add(u64::from_le_bytes(c[o..o + 8].try_into().unwrap()));
                        o += 64;
                    }
                    sink.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                });
                rsecs += t.elapsed().as_secs_f64();
                std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
            }
            eprintln!("expert bench pass {pass} ({} threads): {ntok} tokens x {nexp} experts · experts {:.2} ms/layer = {:.1} GB/s · raw read {:.1} GB/s · hash {hash:016x}", pool.size(), secs * 1e3 / plan.len() as f64, bytes as f64 / secs / 1e9, bytes as f64 / rsecs / 1e9);
        }
        return Ok(());
    }    let use_gpu = std::env::var("LMX_CPU").is_err();
    let mut gm = if use_gpu {
        let probe = hw::probe();
        let gpu_info = probe.compute_gpu().map(|g| (g.index, g.usable_vram_bytes()));
        match gpu_info {
            Some((i, budget)) => {
                let t_up = std::time::Instant::now();
                let ctx = std::env::var("LMX_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32768);
                match gmodel::GpuModel::load(std::sync::Arc::clone(&model), i, ctx, budget, std::env::var("LMX_TURBO").is_ok()) {
                    Ok(mut g) => {
                        g.start_warm(std::env::var("LMX_WARMWAIT").is_ok());
                        eprintln!("GPU: {} · {:.2} GB in VRAM ({} expert cache slots) uploaded in {:.1}s", g.g.name, g.g.vram_used as f64 / 1e9, g.cached_experts().1, t_up.elapsed().as_secs_f64());
                        Some(g)
                    }
                    Err(e) => {
                        eprintln!("GPU unavailable ({e}); using CPU");
                        None
                    }
                }
            }
            None => None,
        }
    } else {
        None
    };
    if let (Some(g), Ok(dir)) = (gm.as_mut(), std::env::var("LMX_TURBO")) {
        let t = std::time::Instant::now();
        g.attach_drafter(std::path::Path::new(&dir))?;
        eprintln!("drafter attached in {:.1}s (tap mode {})", t.elapsed().as_secs_f64(), g.tap_mode);
    }
    let effort = tokenizer::Effort::parse(effort).ok_or("effort must be xhigh, high, low or off")?;
    let text = match msg.strip_prefix('@') {
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("cannot read {p}: {e}"))?,
        None => msg.to_string(),
    };
    let msgs = [tokenizer::ChatMessage::new("user", text)];
    let ids = tokenizer::chat_prompt(&tok, &msgs, effort)?;
    let reps = std::env::var("LMX_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
    for rep in 0..reps {
        if reps > 1 {
            eprintln!("--- run {}", rep + 1);
        }
        let mut s = model.session();
        let mut gs = match gm.as_mut() {
            Some(g) => {
                g.take_stats(1);
                Some(g.session()?)
            }
            None => None,
        };
        let spec = std::env::var("LMX_SPEC").is_ok() && gm.as_ref().map(|g| g.mtp).unwrap_or(false);
        let mtp_prime_on = std::env::var("LMX_MTP_PRIME").is_ok();
        let max_chunk = gm.as_ref().map(|g| g.prefill_chunk()).unwrap_or(gmodel::NB);
        let tb_on = gm.as_ref().map(|g| g.drafter.is_some()).unwrap_or(false);
        let tb_sel = std::env::var("LMX_NOSEL").is_err();
        let tb_log = std::cell::RefCell::new((Vec::<u32>::new(), Vec::<Vec<u32>>::new(), 0f64));
        let mut step = |ts: &[u32], want: bool, swaps: usize, report: Option<(&str, usize)>| -> Result<Option<Vec<f32>>, String> {
            match (gm.as_mut(), gs.as_mut()) {
                (Some(g), Some(gsess)) => {
                    if let Some((label, count)) = report {
                        eprintln!("{label}: {}", g.take_stats(count));
                        if let Some(r) = g.g.prof_report() {
                            eprintln!("{label} {r}");
                        }
                    }
                    if tb_on && ts.len() == 1 && swaps == 3 {
                        let t0 = std::time::Instant::now();
                        let d = g.draft_block(ts[0], gsess.pos, tb_sel)?;
                        let mut lg = tb_log.borrow_mut();
                        lg.0.push(ts[0]);
                        lg.1.push(d);
                        lg.2 += t0.elapsed().as_secs_f64();
                    }
                    let r = g.forward_batch(gsess, ts, want)?;
                    if mtp_prime_on && g.mtp && swaps != 3 && !ts.is_empty() {
                        let pos0 = gsess.pos - ts.len();
                        g.mtp_fill_chunk(ts, pos0)?;
                    }
                    if g.mtp && ts.len() == 1 && !mtp_prime_on {
                        if let Some(lg) = r.as_ref() {
                            let actual = model::argmax(lg);
                            let (pending, mut tot, mut hit) = mtp_probe.get();
                            if let Some(pp) = pending {
                                tot += 1;
                                if pp == actual {
                                    hit += 1;
                                }
                            }
                            let d = g.mtp_draft(Some(0), actual, gsess.pos - 1 + std::env::var("LMX_MTP_SHIFT").map(|_| 1).unwrap_or(0))?;
                            mtp_probe.set((Some(model::argmax(&d)), tot, hit));
                        }
                    }
                    g.maintain_n(ts.len(), swaps)?;
                    Ok(r)
                }
                _ => {
                    let mut r = None;
                    for (i, &t) in ts.iter().enumerate() {
                        r = model.forward(&mut s, t, want && i + 1 == ts.len());
                    }
                    Ok(r)
                }
            }
        };
        if let Ok(pf) = std::env::var("LMX_PPL") {
            let text = std::fs::read_to_string(&pf).map_err(|e| format!("cannot read {pf}: {e}"))?;
            let ids = tok.encode(&text);
            let t0 = std::time::Instant::now();
            let (mut nll, mut top1, mut cnt) = (0f64, 0usize, 0usize);
            let mut lg = step(&ids[..1], true, 3, None)?;
            for i in 1..ids.len() {
                let l = lg.as_ref().ok_or("no logits")?;
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx as f64 + l.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln();
                nll += lse - l[ids[i] as usize] as f64;
                if model::argmax(l) == ids[i] {
                    top1 += 1;
                }
                cnt += 1;
                lg = step(&ids[i..i + 1], true, 3, None)?;
            }
            let secs = t0.elapsed().as_secs_f64();
            drop(step);
            eprintln!("ppl {:.4} · top-1 {:.1}% over {cnt} tokens · {:.2} tok/s", (nll / cnt.max(1) as f64).exp(), 100.0 * top1 as f64 / cnt.max(1) as f64, cnt as f64 / secs);
            if let Some(g) = gm.as_mut() {
                eprintln!("decode: {}", g.take_stats(cnt.max(1)));
            }
            continue;
        }
        let batched = std::env::var("LMX_NOBATCH").is_err();
        let nb = std::env::var("LMX_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(max_chunk).clamp(1, max_chunk);
        let (chunk, swaps) = if batched { (nb, runtime::PREFILL_SWAPS_PER_TOKEN * nb) } else { (1, 48) };
        let t_pre = std::time::Instant::now();
        let mut logits = None;
        let n_chunks = ids.len().div_ceil(chunk);
        for (i, ch) in ids.chunks(chunk).enumerate() {
            logits = step(ch, i + 1 == n_chunks, swaps, None)?;
        }

        let pre = t_pre.elapsed().as_secs_f64();
        eprintln!("prompt: {} tokens in {:.2}s ({:.1} tok/s, {})", ids.len(), pre, ids.len() as f64 / pre, if batched { "batched" } else { "token by token" });
        if let Some(lg) = logits.as_ref() {
            let mut top: Vec<(usize, f32)> = lg.iter().cloned().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("top logits: {}", top.iter().take(5).map(|(i, v)| format!("{i}:{v:.3}")).collect::<Vec<_>>().join(" "));
            if let Ok(p) = std::env::var("LMX_DUMP_LOGITS") {
                let bytes: Vec<u8> = lg.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(&p, bytes).map_err(|e| format!("cannot write {p}: {e}"))?;
            }
        }
        let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
        let mut dec = tokenizer::StreamDecoder::default();
        let t_gen = std::time::Instant::now();
        let pf0 = os::page_faults();
        let mut n = 0;
        let mut out = std::io::stdout();
        let mut spec_stats = (0u64, 0u64, 0u64);
        let tspec = tb_on && std::env::var("LMX_TSPEC").is_ok();
        if tspec {
            drop(step);
            let (g, sess) = (gm.as_mut().unwrap(), gs.as_mut().unwrap());
            g.take_stats(ids.len());
            if let Some(r) = g.g.prof_report() {
                eprintln!("prefill {r}");
            }
            let first = logits.take().ok_or("no logits")?;
            let (k, tries, acc) = turbo_decode(g, sess, &tok, &stops, first, max_new, tb_sel, &mut dec, &mut out)?;
            n = k;
            spec_stats = (tries, acc, 0);
        } else if spec {
            drop(step);
            let (g, sess) = (gm.as_mut().unwrap(), gs.as_mut().unwrap());
            eprintln!("prompt: {}", g.take_stats(ids.len()));
            let prime = mtp_prime_on;
            let first = logits.take().ok_or("no logits")?;
            let (k, tries, acc, offered) = spec_decode(g, sess, &tok, &stops, first, max_new, prime, &mut dec, &mut out)?;
            n = k;
            spec_stats = (tries, acc, offered);
        } else {
            while n < max_new {
                let next = model::argmax(logits.as_ref().ok_or("no logits")?);
                if stops.contains(&next) {
                    break;
                }
                let _ = write!(out, "{}", dec.push(&tok, next));
                let _ = out.flush();
                n += 1;
                logits = step(&[next], true, 3, if n == 1 { Some(("prompt", ids.len())) } else { None })?;
            }
            drop(step);
        }
        eprintln!("page faults during decode: {}", os::page_faults() - pf0);
        if tb_on {
            let lg = tb_log.borrow();
            let (fed, props) = (&lg.0, &lg.1);
            let (mut sum, mut cnt) = (0usize, 0usize);
            let mut per = [0usize; 8];
            for k in 0..fed.len() {
                if k + 7 >= fed.len() {
                    break;
                }
                let mut acc = 0;
                while acc < props[k].len() && fed[k + 1 + acc] == props[k][acc] {
                    acc += 1;
                }
                per[acc.min(7)] += 1;
                sum += 1 + acc;
                cnt += 1;
            }
            eprintln!("turbo: {:.2} tokens per verify pass over {cnt} drafts (selector {}) · draft {:.1} ms · accepted-count histogram {:?}", sum as f64 / cnt.max(1) as f64, if tb_sel { "on" } else { "off" }, lg.2 * 1e3 / props.len().max(1) as f64, per);
            if let Some(p) = props.first() {
                eprintln!("first draft: {:?} -> {:?}", tok.decode(p), tok.decode(&fed[1..fed.len().min(8)]));
            }
        }
        if spec_stats.0 > 0 {
            let den = spec_stats.2.max(1);
            eprintln!("\nspeculation: {}/{} drafts accepted ({:.0}%), {:.2} tokens per verify pass", spec_stats.1, spec_stats.2, 100.0 * spec_stats.1 as f64 / den as f64, n as f64 / spec_stats.0 as f64);
        }
        let gen = t_gen.elapsed().as_secs_f64();
        eprintln!("\ngenerated {n} tokens in {:.1}s ({:.2} tok/s, {})", gen, n as f64 / gen.max(1e-9), if gm.is_some() { "GPU + CPU experts" } else { "CPU" });
        if let Some(g) = gm.as_mut() {
            eprintln!("decode: {}", g.take_stats(n.max(1)));
            let (_, tot, hit) = mtp_probe.get();
            if tot > 0 {
                eprintln!("MTP probe: {hit}/{tot} next-but-one tokens predicted ({:.0}%)", 100.0 * hit as f64 / tot as f64);
            }
            if let Some(r) = g.g.prof_report() {
                eprintln!("decode ({n} tokens) {r}");
            }
        }
    }
    Ok(())
}

fn bench_experts(path: &str) -> Result<(), String> {
    let threads = compute_threads();
    pool::init(threads);
    let model = model::Model::load(std::path::Path::new(path), threads)?;
    let c = &model.cfg;
    let bytes: usize = model.expert_bytes(0, 0).iter().map(|b| b.len()).sum();
    let mut rng = 0x2545F4914F6CDD1Du64;
    let mut next = |m: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % m as u64) as usize
    };
    let m: Vec<f32> = (0..c.hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let nl = 10usize;
    for l in 0..nl {
        for e in 0..c.n_expert {
            std::hint::black_box(model.expert_bytes(l, e).iter().map(|b| b.iter().step_by(4096).fold(0u8, |a, x| a ^ x)).fold(0u8, |a, x| a ^ x));
        }
    }
    let verify = std::env::var("LMX_EXPHASH").is_ok();
    for k in [1usize, 2, 4, 8, 1, 2] {
        let reps = 800 / k;
        let mut hash = 0xcbf29ce484222325u64;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let l = next(nl);
            let idx: Vec<usize> = (0..k).map(|_| next(c.n_expert)).collect();
            let w = vec![1.0 / k as f32; k];
            let y = model.experts_weighted(l, &m, &idx, &w);
            if verify {
                for &v in &y {
                    hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let gb = (reps * k * bytes) as f64 / 1e9;
        eprintln!("{k} experts per call: {:.3} ms per call, {:.1} GB/s ({} threads){}", dt * 1e3 / reps as f64, gb / dt, threads, if verify { format!(" hash {hash:016x}") } else { String::new() });
    }
    Ok(())
}

/// Number of draft tokens fed to a verify pass. `draft_block` only produces
/// `nb_run - 1` candidates, and `forward_verify` refuses more than `df_ck`, so
/// both bounds have to be applied here (LMX_DNB=auto shrinks `nb_run` to
/// df_ck+1, which can be smaller than the LMX_DFK default of 7).
fn turbo_k(kmax: usize, left: usize, cands: usize, df_ck: usize) -> usize {
    kmax.min(left).min(cands).min(df_ck)
}

#[allow(clippy::too_many_arguments)]
fn turbo_decode(g: &mut gmodel::GpuModel, sess: &mut gmodel::GSession, tok: &tokenizer::Tokenizer, stops: &[u32], first: Vec<f32>, max_new: usize, sel: bool, dec: &mut tokenizer::StreamDecoder, out: &mut std::io::Stdout) -> Result<(usize, u64, u64), String> {
    use std::io::Write;
    let kmax = std::env::var("LMX_DFK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(7).clamp(1, 7);
    let mut n = 0usize;
    let (mut tries, mut acc_total) = (0u64, 0u64);
    let mut tm = [0f64; 3];
    let mut emit = |t: u32, n: &mut usize| {
        let _ = write!(out, "{}", dec.push(tok, t));
        let _ = out.flush();
        *n += 1;
    };
    let mut a = model::argmax(&first);
    if stops.contains(&a) {
        return Ok((0, 0, 0));
    }
    emit(a, &mut n);
    'outer: while n < max_new {
        let t0 = std::time::Instant::now();
        let d = g.draft_block(a, sess.pos, sel)?;
        let k = turbo_k(kmax, max_new - n, d.len(), g.df_ck);
        let mut toks = vec![a];
        toks.extend_from_slice(&d[..k]);
        let t1 = std::time::Instant::now();
        let before = sess.clone();
        let t = g.forward_verify_argmax(sess, &toks)?;
        g.maintain_n(toks.len(), 3)?;
        let t2 = std::time::Instant::now();
        let mut acc = 0;
        while acc < k && d[acc] == t[acc] {
            acc += 1;
        }
        if acc < k {
            g.rollback_to(sess, &before, &toks, acc)?;
        }
        tm[0] += (t1 - t0).as_secs_f64();
        tm[1] += (t2 - t1).as_secs_f64();
        tm[2] += t2.elapsed().as_secs_f64();
        tries += 1;
        acc_total += acc as u64;
        for &x in &d[..acc] {
            if stops.contains(&x) {
                break 'outer;
            }
            emit(x, &mut n);
        }
        a = t[acc];
        if stops.contains(&a) {
            break;
        }
        emit(a, &mut n);
    }
    let kk = tries.max(1) as f64;
    eprintln!("\nper verify pass: draft {:.1} ms · verify {:.1} ms · rollback {:.1} ms · {:.2} tokens per pass", tm[0] * 1e3 / kk, tm[1] * 1e3 / kk, tm[2] * 1e3 / kk, n as f64 / kk);
    Ok((n, tries, acc_total))
}

fn spec_decode(g: &mut gmodel::GpuModel, sess: &mut gmodel::GSession, tok: &tokenizer::Tokenizer, stops: &[u32], first: Vec<f32>, max_new: usize, prime: bool, dec: &mut tokenizer::StreamDecoder, out: &mut std::io::Stdout) -> Result<(usize, u64, u64, u64), String> {
    use std::io::Write;
    let mut n = 0usize;
    let (mut tries, mut acc, mut offered) = (0u64, 0u64, 0u64);
    let mut off_at = [0u64; 8];
    let mut acc_at = [0u64; 8];
    let mut tm = [0f64; 4];
    let mut emit = |t: u32, n: &mut usize| {
        let _ = write!(out, "{}", dec.push(tok, t));
        let _ = out.flush();
        *n += 1;
    };
    let cur = model::argmax(&first);
    if stops.contains(&cur) {
        return Ok((0, 0, 0, 0));
    }
    emit(cur, &mut n);
    // Prime the draft KV for `cur` at its target position using the last prompt hidden row.
    if prime && sess.pos > 0 {
        g.mtp_fill_prev(cur, sess.pos)?;
    }
    let lg = g.forward_batch(sess, &[cur], true)?.ok_or("no logits")?;
    g.maintain_n(1, 3)?;
    let mut kq = 0usize;
    let mut a = model::argmax(&lg);
    let nmax = std::env::var("LMX_MTP_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, 7);
    'outer: while n < max_new && !stops.contains(&a) {
        emit(a, &mut n);
        let q = sess.pos; // target position where `a` will be consumed
        let reach = (max_new - n).min(nmax).min(g.ck_cap);
        if reach == 0 {
            break;
        }
        let t0 = std::time::Instant::now();
        let mut drafts: Vec<u32> = Vec::with_capacity(reach);
        let mut tok = a;
        for i in 0..reach {
            let lg = if i == 0 { g.mtp_draft(Some(kq), tok, q + i)? } else { g.mtp_draft_chain(tok, q + i)? };
            let d = model::argmax(&lg);
            drafts.push(d);
            tok = d;
            if stops.contains(&d) {
                break;
            }
        }
        let t1 = std::time::Instant::now();
        let mut toks = Vec::with_capacity(1 + drafts.len());
        toks.push(a);
        toks.extend_from_slice(&drafts);
        let before = sess.clone();
        let pred = g.forward_verify_argmax(sess, &toks)?;
        g.maintain_n(toks.len(), 3)?;
        let t2 = std::time::Instant::now();
        tm[0] += (t1 - t0).as_secs_f64();
        tm[1] += (t2 - t1).as_secs_f64();
        tries += 1;
        let mut acc_this = 0usize;
        while acc_this < drafts.len() && pred[acc_this] == drafts[acc_this] {
            acc_this += 1;
        }
        acc += acc_this as u64;
        offered += drafts.len() as u64;
        for i in 0..drafts.len() {
            off_at[i] += 1;
        }
        for i in 0..acc_this {
            acc_at[i] += 1;
        }
        if acc_this < drafts.len() {
            let t4 = std::time::Instant::now();
            g.rollback_to(sess, &before, &toks, acc_this)?;
            tm[3] += t4.elapsed().as_secs_f64();
        }
        // Restore the MTP partial indexer state after position q, then re-key the
        // accepted draft KV cells with target hidden rows (catch-up).
        let t3 = std::time::Instant::now();
        g.mtp_restore_ik();
        if acc_this > 0 {
            g.mtp_fill_catchup(&drafts[..acc_this], q + 1)?;
        }
        tm[2] += t3.elapsed().as_secs_f64();
        for &d in &drafts[..acc_this] {
            if stops.contains(&d) || n >= max_new {
                break 'outer;
            }
            emit(d, &mut n);
        }
        if n >= max_new {
            break;
        }
        a = pred[acc_this];
        kq = acc_this;
    }
    let k = tries.max(1) as f64;
    eprintln!("
per verify pass: draft {:.1} ms · verify {:.1} ms · MTP fill {:.1} ms · rollback {:.1} ms", tm[0] * 1e3 / k, tm[1] * 1e3 / k, tm[2] * 1e3 / k, tm[3] * 1e3 / k);
    if std::env::var("LMX_MTP_STATS").is_ok() {
        let per: Vec<String> = (0..8).filter(|&i| off_at[i] > 0).map(|i| format!("d{}: {}/{} {:.0}%", i + 1, acc_at[i], off_at[i], 100.0 * acc_at[i] as f64 / off_at[i] as f64)).collect();
        eprintln!("draft depth: {}", per.join(" · "));
    }
    Ok((n, tries, acc, offered))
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
            if let Err(e) = generate_cli(p, msg, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(48), args.get(4).map(String::as_str).unwrap_or("off")) {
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
            if let Err(e) = bench_experts(p) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("dq-cmp") => {
            let (Some(a), Some(b), Some(name)) = (args.get(1), args.get(2), args.get(3)) else {
                eprintln!("usage: tierfall-engine dq-cmp <a.gguf> <b.gguf> <tensor name> [rows]");
                std::process::exit(2);
            };
            if let Err(e) = dq_cmp_cli(a, b, name, args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64)) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("gpu-mv") => {
            let (Some(p), Some(name)) = (args.get(1), args.get(2)) else {
                eprintln!("usage: tierfall-engine gpu-mv <shard.gguf> <tensor name>");
                std::process::exit(2);
            };
            if let Err(e) = gpu_mv_cli(p, name, args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1)) {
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

fn dq_cmp_cli(a: &str, b: &str, name: &str, nrows: usize) -> Result<(), String> {
    let load = |p: &str| -> Result<(Vec<f32>, String, usize, usize), String> {
        let gm = gguf::Model::open(p)?;
        let (shard, t) = gm.tensors().find(|(_, t)| t.name == name).ok_or(format!("no tensor {name} in {p}"))?;
        let map = os::MappedFile::open(&shard.path)?;
        let start = (shard.data_offset + t.offset) as usize;
        let data = &map.bytes()[start..start + t.n_bytes as usize];
        let (_, blk, bsz) = gguf::type_info(t.ggml_type).unwrap();
        let cols = t.dims[0] as usize;
        let rows = (t.n_elements / t.dims[0]) as usize;
        let row_bytes = (t.dims[0] / blk * bsz) as usize;
        let take = nrows.min(rows);
        let step = (rows / take).max(1);
        let mut out = vec![0f32; take * cols];
        for k in 0..take {
            let r = k * step;
            quant::dequantize(t.ggml_type, &data[r * row_bytes..(r + 1) * row_bytes], cols, &mut out[k * cols..(k + 1) * cols])?;
        }
        Ok((out, t.type_name().to_string(), cols, take))
    };
    let (x, ta, cols, take) = load(a)?;
    let (y, tb, cols_b, take_b) = load(b)?;
    if cols != cols_b || take != take_b {
        return Err(format!("shape differs: {cols}x{take} vs {cols_b}x{take_b}"));
    }
    let (mut worst, mut sum) = (1f64, 0f64);
    for k in 0..take {
        let (p, q) = (&x[k * cols..(k + 1) * cols], &y[k * cols..(k + 1) * cols]);
        let dot: f64 = p.iter().zip(q).map(|(u, v)| *u as f64 * *v as f64).sum();
        let na: f64 = p.iter().map(|u| (*u as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = q.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let cs = dot / (na * nb).max(1e-30);
        if cs < 0.9 && std::env::var("LMX_DQROWS").is_ok() {
            println!("  row {k}: cos {cs:.4} norms {na:.4} vs {nb:.4} first {:?} vs {:?}", &p[..4.min(cols)], &q[..4.min(cols)]);
        }
        worst = worst.min(cs);
        sum += cs;
    }
    let ra: f64 = x.iter().map(|u| (*u as f64).powi(2)).sum::<f64>().sqrt();
    let rb: f64 = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
    println!("{name}: {ta} vs {tb} · {take} rows · mean cos {:.4} · worst {:.4} · norm ratio {:.3}", sum / take as f64, worst, rb / ra.max(1e-30));
    Ok(())
}
#[cfg(test)]
mod turbo_decode_tests {
    use super::*;

    /// LMX_DNB=auto (nb_run=df_ck+1) or a manual nb smaller than LMX_DFK must
    /// never index past `d` or exceed `forward_verify`'s 1+df_ck token limit.
    #[test]
    fn turbo_k_respects_candidates_and_ck() {
        assert_eq!(turbo_k(7, 192, 7, 7), 7); // default DNB=off, DFK=7
        assert_eq!(turbo_k(7, 192, 4, 4), 4); // LMX_DFCK=4, LMX_DNB=auto
        assert_eq!(turbo_k(7, 192, 2, 4), 2); // LMX_DNB=3
        assert_eq!(turbo_k(7, 3, 4, 4), 3);   // near max_new
        assert_eq!(turbo_k(1, 192, 4, 4), 1);
        assert_eq!(turbo_k(7, 0, 4, 4), 0);
    }
}
