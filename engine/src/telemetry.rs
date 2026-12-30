// Live telemetry for the API server: current request phase, decode speed, prefill
// progress, expert cache counters, and GPU health (temperature, utilization, VRAM).
use crate::json::Json;
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Loading,
    Prefill,
    Decode,
}

impl Phase {
    fn as_str(self) -> &'static str {
        match self {
            Phase::Idle => "idle",
            Phase::Loading => "loading",
            Phase::Prefill => "prefill",
            Phase::Decode => "decode",
        }
    }
}

#[derive(Clone, Default)]
struct RawCache {
    hits: u64,
    misses: u64,
    swaps: u64,
    slots_used: usize,
    slots_total: usize,
}

#[derive(Clone)]
struct Last {
    at_ms: u64,
    ok: bool,
    cancelled: bool,
    error: Option<String>,
    tokens: usize,
    secs: f64,
    tok_s: f64,
    prompt_tokens: usize,
    reused_tokens: usize,
    ttft_ms: f64,
    effort: String,
    cache: RawCache,
    hit_rate: Option<f64>,
}

#[derive(Clone, Default)]
struct GpuSample {
    name: String,
    temp_c: Option<f64>,
    util: Option<f64>,
    mem_used_mb: Option<f64>,
    mem_total_mb: Option<f64>,
    power_w: Option<f64>,
    fan_pct: Option<f64>,
    ram_used_mb: Option<f64>,
    ram_total_mb: Option<f64>,
    at: Option<Instant>,
}

struct State {
    loaded: bool,
    model: String,
    variant: String,
    context: usize,
    turbo: bool,
    effort: String,
    phase: Phase,
    gpu_name: String,
    vram_used: u64,
    vram_budget: u64,
    slots_used: usize,
    slots_total: usize,
    request_start: Option<Instant>,
    prompt_tokens: usize,
    reused_tokens: usize,
    prefill_read: usize,
    prefill_total: usize,
    ttft_ms: f64,
    decode_start: Option<Instant>,
    decode_tokens: usize,
    thinking: bool,
    spec_n: u32,
    spec_tok: u32,
    cache_base: RawCache,
    cache_end: Option<RawCache>,
    last_cache: RawCache,
    last_hit_rate: Option<f64>,
    last: Option<Last>,
    error: Option<String>,
    gpu: GpuSample,
}

impl Default for State {
    fn default() -> Self {
        State {
            loaded: false,
            model: String::new(),
            variant: String::new(),
            context: 0,
            turbo: false,
            effort: "off".into(),
            phase: Phase::Idle,
            gpu_name: String::new(),
            vram_used: 0,
            vram_budget: 0,
            slots_used: 0,
            slots_total: 0,
            request_start: None,
            prompt_tokens: 0,
            reused_tokens: 0,
            prefill_read: 0,
            prefill_total: 0,
            ttft_ms: 0.0,
            decode_start: None,
            decode_tokens: 0,
            thinking: false,
            spec_n: 0,
            spec_tok: 0,
            cache_base: RawCache::default(),
            cache_end: None,
            last_cache: RawCache::default(),
            last_hit_rate: None,
            last: None,
            error: None,
            gpu: GpuSample::default(),
        }
    }
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

pub fn is_loaded() -> bool {
    lock().loaded
}

pub fn set_loading() {
    let mut s = lock();
    if !s.loaded {
        s.phase = Phase::Loading;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn set_engine(model: &str, variant: Option<&str>, context: usize, turbo: bool, gpu_name: &str, vram_used: u64, vram_budget: u64, slots_used: usize, slots_total: usize) {
    let mut s = lock();
    s.loaded = true;
    s.model = model.to_string();
    s.variant = variant.unwrap_or("").to_string();
    s.context = context;
    s.turbo = turbo;
    s.gpu_name = gpu_name.to_string();
    s.vram_used = vram_used;
    s.vram_budget = vram_budget;
    s.slots_used = slots_used;
    s.slots_total = slots_total;
    s.error = None;
    if s.phase == Phase::Loading {
        s.phase = Phase::Idle;
    }
}

pub fn set_unloaded() {
    let mut s = lock();
    s.loaded = false;
    s.phase = Phase::Idle;
    s.request_start = None;
    s.decode_start = None;
    s.decode_tokens = 0;
    s.prefill_read = 0;
    s.prefill_total = 0;
    s.ttft_ms = 0.0;
    s.vram_used = 0;
    s.vram_budget = 0;
    s.slots_used = 0;
    s.slots_total = 0;
}

/// Claim the loading state for a background `/v1/model/load`.
pub fn try_start_loading() -> bool {
    let mut s = lock();
    if s.loaded || s.phase == Phase::Loading {
        return false;
    }
    s.phase = Phase::Loading;
    s.error = None;
    true
}

pub fn load_failed(message: &str) {
    let mut s = lock();
    s.loaded = false;
    s.phase = Phase::Idle;
    s.error = Some(message.to_string());
}

pub fn model_info() -> (String, Option<String>, usize) {
    let s = lock();
    let variant = if s.variant.is_empty() { None } else { Some(s.variant.clone()) };
    (s.model.clone(), variant, s.context)
}

pub fn cache_base(hits: u64, misses: u64, swaps: u64) {
    let mut s = lock();
    s.cache_base = RawCache { hits, misses, swaps, slots_used: s.slots_used, slots_total: s.slots_total };
    s.cache_end = None;
}

pub fn cache_end(hits: u64, misses: u64, swaps: u64, slots_used: usize, slots_total: usize) {
    let mut s = lock();
    s.cache_end = Some(RawCache { hits, misses, swaps, slots_used, slots_total });
    s.slots_used = slots_used;
    s.slots_total = slots_total;
}

pub fn request_started(prompt_tokens: usize, reused_tokens: usize, effort: &str) {
    let mut s = lock();
    let now = Instant::now();
    s.request_start = Some(now);
    s.prompt_tokens = prompt_tokens;
    s.reused_tokens = reused_tokens;
    s.prefill_read = reused_tokens.min(prompt_tokens);
    s.prefill_total = prompt_tokens;
    s.ttft_ms = 0.0;
    s.decode_start = None;
    s.decode_tokens = 0;
    s.thinking = false;
    s.spec_n = 0;
    s.spec_tok = 0;
    s.effort = effort.to_string();
    s.phase = Phase::Prefill;
    s.error = None;
    s.cache_end = None;
}

pub fn prefill_progress(read: usize) {
    let mut s = lock();
    s.prefill_read = read.min(s.prefill_total);
}

pub fn decode_started(ttft_ms: f64) {
    let mut s = lock();
    s.ttft_ms = ttft_ms;
    s.prefill_read = s.prefill_total;
    s.decode_start = Some(Instant::now());
    s.decode_tokens = 0;
    s.phase = Phase::Decode;
}

pub fn token(thinking: bool) {
    let mut s = lock();
    if s.phase == Phase::Decode {
        s.decode_tokens += 1;
        s.thinking = thinking;
    }
}

pub fn spec_progress(verifies: u32, tokens: u32) {
    let mut s = lock();
    s.spec_n = verifies;
    s.spec_tok = tokens;
}

pub fn request_done(tokens: usize, secs: f64, cancelled: bool) {
    let mut s = lock();
    let now = now_ms();
    let base = s.cache_base.clone();
    let end = s.cache_end.clone().unwrap_or(RawCache { hits: base.hits, misses: base.misses, swaps: base.swaps, slots_used: s.slots_used, slots_total: s.slots_total });
    let hits = end.hits.saturating_sub(base.hits);
    let misses = end.misses.saturating_sub(base.misses);
    let swaps = end.swaps.saturating_sub(base.swaps);
    let cache = RawCache { hits, misses, swaps, slots_used: end.slots_used, slots_total: end.slots_total };
    let hit_rate = if hits + misses > 0 { Some(100.0 * hits as f64 / (hits + misses) as f64) } else { None };
    let tok_s = if tokens > 1 { (tokens - 1) as f64 / secs.max(1e-9) } else { 0.0 };
    s.last_cache = cache.clone();
    s.last_hit_rate = hit_rate;
    s.last = Some(Last {
        at_ms: now,
        ok: true,
        cancelled,
        error: None,
        tokens,
        secs,
        tok_s,
        prompt_tokens: s.prompt_tokens,
        reused_tokens: s.reused_tokens,
        ttft_ms: s.ttft_ms,
        effort: s.effort.clone(),
        cache,
        hit_rate,
    });
    s.phase = Phase::Idle;
    s.decode_start = None;
    s.request_start = None;
    s.cache_end = None;
}

pub fn request_failed(message: &str) {
    let mut s = lock();
    s.phase = Phase::Idle;
    s.decode_start = None;
    s.request_start = None;
    s.error = Some(message.to_string());
    s.last = Some(Last {
        at_ms: now_ms(),
        ok: false,
        cancelled: false,
        error: Some(message.to_string()),
        tokens: 0,
        secs: 0.0,
        tok_s: 0.0,
        prompt_tokens: s.prompt_tokens,
        reused_tokens: s.reused_tokens,
        ttft_ms: 0.0,
        effort: s.effort.clone(),
        cache: RawCache::default(),
        hit_rate: None,
    });
}

fn parse_num(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() || t.starts_with('[') {
        return None;
    }
    t.parse::<f64>().ok()
}

fn host_ram() -> (Option<f64>, Option<f64>) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else { return (None, None) };
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("MemTotal:") {
            total = v.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()).map(|kb| kb / 1024.0);
        } else if let Some(v) = line.strip_prefix("MemAvailable:") {
            avail = v.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()).map(|kb| kb / 1024.0);
        }
    }
    match (total, avail) {
        (Some(t), Some(a)) => (Some((t - a).max(0.0)), Some(t)),
        (Some(t), None) => (None, Some(t)),
        _ => (None, None),
    }
}

fn sample_gpu() -> GpuSample {
    let mut out = GpuSample::default();
    let (ram_used, ram_total) = host_ram();
    out.ram_used_mb = ram_used;
    out.ram_total_mb = ram_total;
    out.at = Some(Instant::now());
    let query = "name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,fan.speed";
    let Ok(o) = std::process::Command::new("nvidia-smi").args(["--query-gpu", query, "--format=csv,noheader,nounits"]).output() else {
        return out;
    };
    let text = String::from_utf8_lossy(&o.stdout);
    let Some(line) = text.lines().find(|l| !l.trim().is_empty()) else { return out };
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    if let Some(name) = cols.first() {
        out.name = name.to_string();
    }
    out.temp_c = cols.get(1).and_then(|v| parse_num(v));
    out.util = cols.get(2).and_then(|v| parse_num(v));
    out.mem_used_mb = cols.get(3).and_then(|v| parse_num(v));
    out.mem_total_mb = cols.get(4).and_then(|v| parse_num(v));
    out.power_w = cols.get(5).and_then(|v| parse_num(v));
    out.fan_pct = cols.get(6).and_then(|v| parse_num(v));
    out
}

pub fn start_sampler() {
    static START: Once = Once::new();
    START.call_once(|| {
        let first = sample_gpu();
        lock().gpu = first;
        let _ = std::thread::Builder::new().name("lmx-gpu-sampler".into()).spawn(|| loop {
            std::thread::sleep(Duration::from_secs(2));
            let sample = sample_gpu();
            lock().gpu = sample;
        });
    });
}

fn num_or_null(v: Option<f64>) -> Json {
    match v {
        Some(x) if x.is_finite() => Json::from((x * 10.0).round() / 10.0),
        _ => Json::Null,
    }
}

/// JSON snapshot served by `/stats` and `/v1/stats`.
pub fn snapshot_json(default_context: usize) -> String {
    let s = lock();
    let now = Instant::now();
    let context = if s.context > 0 { s.context } else { default_context };
    let mut root = Json::obj()
        .set("ok", true)
        .set("server", "tierfall-engine")
        .set("version", crate::VERSION)
        .set("loaded", s.loaded)
        .set("model", s.model.as_str())
        .set("variant", s.variant.as_str())
        .set("turbo", s.turbo)
        .set("effort", s.effort.as_str())
        .set("context", context)
        .set("state", s.phase.as_str());

    let mut request = Json::Null;
    if matches!(s.phase, Phase::Prefill | Phase::Decode) {
        let elapsed_ms = s.request_start.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
        let pct = if s.prefill_total > s.reused_tokens {
            100.0 * (s.prefill_read.saturating_sub(s.reused_tokens)) as f64 / (s.prefill_total - s.reused_tokens) as f64
        } else if s.prefill_total > 0 {
            100.0
        } else {
            0.0
        };
        let decode_ms = s.decode_start.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
        let tok_s = if s.decode_start.is_some() && s.decode_tokens > 1 && decode_ms > 1.0 {
            (s.decode_tokens - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let per_verify = if s.spec_n > 0 { s.spec_tok as f64 / s.spec_n as f64 } else { 0.0 };
        request = Json::obj()
            .set("state", s.phase.as_str())
            .set("effort", s.effort.as_str())
            .set("elapsed_ms", elapsed_ms.round())
            .set("prompt_tokens", s.prompt_tokens)
            .set("reused_tokens", s.reused_tokens)
            .set("prefill_read", s.prefill_read)
            .set("prefill_total", s.prefill_total)
            .set("prefill_percent", ((pct.clamp(0.0, 100.0)) * 10.0).round() / 10.0)
            .set("ttft_ms", s.ttft_ms.round())
            .set("decode_tokens", s.decode_tokens)
            .set("decode_ms", decode_ms.round())
            .set("tok_s", (tok_s * 10.0).round() / 10.0)
            .set("thinking", s.thinking)
            .set("spec_verifies", s.spec_n)
            .set("spec_tokens", s.spec_tok)
            .set("tokens_per_verify", (per_verify * 100.0).round() / 100.0);
    }
    root = root.set("request", request);

    let last = match &s.last {
        Some(l) => Json::obj()
            .set("at", l.at_ms)
            .set("ok", l.ok)
            .set("cancelled", l.cancelled)
            .set("error", l.error.clone())
            .set("tokens", l.tokens)
            .set("secs", (l.secs * 1000.0).round() / 1000.0)
            .set("tok_s", (l.tok_s * 10.0).round() / 10.0)
            .set("prompt_tokens", l.prompt_tokens)
            .set("reused_tokens", l.reused_tokens)
            .set("ttft_ms", l.ttft_ms.round())
            .set("effort", l.effort.as_str())
            .set("hits", l.cache.hits)
            .set("misses", l.cache.misses)
            .set("swaps", l.cache.swaps)
            .set("slots_used", l.cache.slots_used)
            .set("slots_total", l.cache.slots_total)
            .set("hit_rate", num_or_null(l.hit_rate)),
        None => Json::Null,
    };
    root = root.set("last", last);

    let cache = &s.last_cache;
    let hit_rate = s.last_hit_rate.unwrap_or(0.0);
    root = root.set(
        "engine",
        Json::obj()
            .set("gpu", s.gpu_name.as_str())
            .set("vram_used", s.vram_used)
            .set("vram_budget", s.vram_budget)
            .set("slots_used", s.slots_used)
            .set("slots_total", s.slots_total)
            .set("cache_hits", cache.hits)
            .set("cache_misses", cache.misses)
            .set("cache_swaps", cache.swaps)
            .set("cache_hit_rate", (hit_rate * 10.0).round() / 10.0)
            .set("context_max", context),
    );

    let gpu_age = s.gpu.at.map(|t| now.saturating_duration_since(t).as_secs_f64().round());
    root = root.set(
        "gpu",
        Json::obj()
            .set("name", if s.gpu.name.is_empty() { s.gpu_name.as_str() } else { s.gpu.name.as_str() })
            .set("temp_c", num_or_null(s.gpu.temp_c))
            .set("util", num_or_null(s.gpu.util))
            .set("mem_used_mb", num_or_null(s.gpu.mem_used_mb))
            .set("mem_total_mb", num_or_null(s.gpu.mem_total_mb))
            .set("power_w", num_or_null(s.gpu.power_w))
            .set("fan_pct", num_or_null(s.gpu.fan_pct))
            .set("age_s", gpu_age.unwrap_or(0.0)),
    );
    root = root.set(
        "host",
        Json::obj()
            .set("ram_used_mb", num_or_null(s.gpu.ram_used_mb))
            .set("ram_total_mb", num_or_null(s.gpu.ram_total_mb)),
    );
    if let Some(e) = &s.error {
        root = root.set("error", e.as_str());
    }
    root.to_string()
}
