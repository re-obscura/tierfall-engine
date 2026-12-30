use crate::gguf;
use crate::gmodel::{GSession, GpuModel};
use crate::ipc;
use crate::json::Json;
use crate::model;
use crate::tokenizer::{self, ChatMessage, Effort, StreamDecoder};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

mod gpu_state;
mod out;
mod tool_parse;
mod turn;

use gpu_state::*;
use out::*;
use tool_parse::*;
use turn::*;
pub use gpu_state::GpuState;
pub(crate) use gpu_state::Fit;
pub use tool_parse::{parse_call, parse_lfm_calls};
#[cfg(test)]
 pub use tool_parse::client_tests;

const STYLE: &str = "When you write code in a reply, or a whole file such as a web page, put it in a fenced code block with its language after the opening fence, for example ```html. Write everything else as normal text, with headings, lists or tables where they help.";
const DIRECT: &str = "Thinking is off. Begin with the answer itself. Never write down your reasoning, plans, notes to yourself or remarks about what the user is asking.";
const PLAIN: &str = "Tools are turned off in this request, so you cannot create or save files, run commands or browse the web. If the user asks for that, give them the full result directly here.";

fn positional(name: &str, i: usize) -> Option<&'static str> {
    let order: &[&str] = match name {
        "read" => &["path", "offset", "limit"],
        "write" => &["path", "content"],
        "edit" => &["path", "old", "new", "all"],
        "find" => &["name", "text", "path"],
        "shell" => &["command", "dir", "background", "task"],
        "browser" => &["action", "query", "url", "ref", "text", "path", "index"],
        "ask" => &["question"],
        "video" => &["action", "path"],
        _ => &[],
    };
    order.get(i).copied()
}

pub struct Engine {
    pub model: Option<Arc<model::Model>>,
    pub gpu: std::sync::Mutex<Option<GpuState>>,
    pub tok: tokenizer::Tokenizer,
    usage_path: PathBuf,
    #[allow(dead_code)]
    pub turbo: bool,
    #[allow(dead_code)]
    pub slow: Option<String>,
}

fn read_usage(path: &Path, n_layer: usize, n_expert: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(path).ok()?;
    if b.len() != 8 + n_layer * n_expert * 4 || u32::from_le_bytes(b[0..4].try_into().ok()?) as usize != n_layer || u32::from_le_bytes(b[4..8].try_into().ok()?) as usize != n_expert {
        return None;
    }
    let v: Vec<f32> = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    v.iter().all(|x| x.is_finite() && *x >= 0.0).then_some(v)
}

fn write_usage(path: &Path, n_layer: usize, n_expert: usize, v: &[f32]) {
    let mut b = Vec::with_capacity(8 + v.len() * 4);
    b.extend_from_slice(&(n_layer as u32).to_le_bytes());
    b.extend_from_slice(&(n_expert as u32).to_le_bytes());
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, &b).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

impl Engine {
    pub fn save_usage(&self) {
        let snapshot = self.gpu.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|st| st.model.usage());
        if let Some((nl, ne, v)) = snapshot {
            write_usage(&self.usage_path, nl, ne, &v);
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let snapshot = self.gpu.get_mut().unwrap_or_else(|e| e.into_inner()).as_ref().map(|st| st.model.usage());
        if let Some((nl, ne, v)) = snapshot {
            write_usage(&self.usage_path, nl, ne, &v);
        }
    }
}

pub static WARMING: AtomicBool = AtomicBool::new(false);

struct Warming;

impl Drop for Warming {
    fn drop(&mut self) {
        WARMING.store(false, Ordering::Relaxed);
    }
}

pub fn await_warm(cancel: &AtomicBool) {
    while cfg!(target_os = "macos") && WARMING.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

pub fn start_ram_warm(e: &Engine) {
    let mut gpu = e.gpu.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(st) = gpu.as_mut() {
        st.model.start_warm_reported();
    }
}

struct WarmBar;

impl Drop for WarmBar {
    fn drop(&mut self) {
        crate::gmodel::warm_report_end();
    }
}

pub fn warm(engine: std::sync::Weak<Engine>) {
    let on = Warming;
    let _on = on;
    let t0 = std::time::Instant::now();
    let mut total = 0;
    let mac = cfg!(target_os = "macos");
    let bar = mac.then_some(WarmBar);
    loop {
        let Some(e) = engine.upgrade() else { return };
        let mut gpu = e.gpu.lock().unwrap_or_else(|p| p.into_inner());
        let Some(st) = gpu.as_mut() else { return };
        if mac && total == 0 {
            let (held, all) = st.model.cached_experts();
            crate::gmodel::warm_report_begin(all.saturating_sub(held));
        }
        let filled = st.model.warm_step(if mac { 64 } else { 24 }).unwrap_or(0);
        total += filled;
        if mac {
            crate::gmodel::warm_report_at(total);
        }
        if filled == 0 {
            if mac {
                drop(bar);
                st.model.start_warm(false);
            }
            ipc::log("info", format!("gpu cache filled with {total} experts in {:.1}s", t0.elapsed().as_secs_f64()));
            return;
        }
        drop(gpu);
        drop(e);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}


pub fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("LMX_MODELS") {
        return PathBuf::from(p);
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let mut candidates = Vec::new();
    if let Some(dir) = exe.parent() {
        candidates.push(dir.join("models"));
        let mut up = dir.to_path_buf();
        for _ in 0..4 {
            if let Some(p) = up.parent() {
                up = p.to_path_buf();
                candidates.push(up.join("models"));
            }
        }
    }
    candidates.into_iter().find(|p| p.is_dir()).unwrap_or_else(|| PathBuf::from("models"))
}

fn is_weights(name: &str) -> bool {
    name.ends_with(".gguf") && !name.starts_with("mtp-") && !name.starts_with("mmproj")
}

pub fn find_model_file(id: &str) -> Option<PathBuf> {
    find_variant(id, None)
}

pub fn find_variant(id: &str, prefer: Option<&str>) -> Option<PathBuf> {
    let root = models_dir().join(id);
    let mut dirs = Vec::new();
    if let Some(p) = prefer.filter(|p| !p.is_empty() && !p.contains(['/', '\\', ':']) && p != &"..") {
        if root.join(p).is_dir() {
            dirs.push(root.join(p));
        }
    }
    if let Some(spec) = crate::catalog::MODELS.iter().find(|m| m.id == id) {
        let mut vs: Vec<&crate::catalog::Variant> = spec.variants.iter().collect();
        vs.sort_by_key(|v| (Some(v.id) != prefer, std::cmp::Reverse(v.quality)));
        dirs.extend(vs.iter().map(|v| root.join(v.dir)));
    }
    dirs.push(root.clone());
    if let Ok(rd) = std::fs::read_dir(&root) {
        dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
    }
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).map(is_weights).unwrap_or(false)).collect();
        files.sort();
        for f in files {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.contains("-of-") && !name.contains("-00001-of-") {
                continue;
            }
            if let Ok(m) = gguf::Model::open(&f) {
                if m.missing.is_empty() && m.shards.iter().all(|s| s.complete) {
                    return Some(f);
                }
            }
        }
    }
    None
}

pub fn drafter_dir(id: &str) -> Option<PathBuf> {
    if std::env::var("LMX_NOTURBO").is_ok() {
        return None;
    }
    let ok = |p: PathBuf| (p.join("model.safetensors").is_file() && p.join("config.json").is_file()).then_some(p);
    if let Ok(name) = std::env::var("LMX_DRAFTER") {
        if !name.is_empty() {
            let p = PathBuf::from(&name);
            let p = if p.is_absolute() { p } else { models_dir().join(id).join(p) };
            return ok(p);
        }
    }
    let rd = std::fs::read_dir(models_dir().join(id)).ok()?;
    let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    for want in ["turbo-universal", "turbo-dari", "turbo"] {
        if let Some(p) = entries.iter().find(|p| p.file_name().and_then(|n| n.to_str()) == Some(want)) {
            if let Some(good) = ok(p.clone()) {
                return Some(good);
            }
        }
    }
    None
}

fn variant_at(id: &str, path: &Path) -> Option<String> {
    let dir = path.parent()?.file_name()?.to_str()?;
    let known = crate::catalog::MODELS.iter().find(|m| m.id == id)?.variants.iter().find(|v| v.dir == dir);
    known.map(|v| v.id.to_string()).or_else(|| (dir != id).then(|| dir.to_string()))
}

pub fn variant_for(id: &str, prefer: &str) -> Option<String> {
    variant_at(id, &find_variant(id, Some(prefer))?)
}

pub fn load(id: &str, threads: usize, context: usize, prefer: Option<&str>, turbo: bool) -> Result<(Engine, Option<String>), String> {
    let mtp_api = mtp_api_on();
    let explicit_mtp = if mtp_api { std::env::var("LMX_MTP").ok().filter(|p| !p.is_empty()) } else { None };
    let path = find_variant(id, prefer).ok_or(format!("{id} is not downloaded yet"))?;
    let used = variant_at(id, &path);
    // Auto-attach the loaded main GGUF for native MTP if LMX_MTP is unset.
    let mtp_path = if mtp_api {
        explicit_mtp.or_else(|| Some(path.to_string_lossy().into_owned()))
    } else {
        None
    };
    let tdir = if turbo && mtp_path.is_none() { drafter_dir(id) } else { None };
    let mut active = false;
    ipc::log("info", format!("loading {}", path.display()));
    let usage_path = path.parent().map(|p| p.join("expert-usage.bin")).unwrap_or_else(|| PathBuf::from("expert-usage.bin"));
    let head = gguf::Gguf::open(&path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&head)?;
    let mut base_model = model::Model::load(Path::new(&path), threads)?;
    if let Some(p) = &mtp_path {
        match base_model.attach(Path::new(p)) {
            Ok(n) => ipc::log("info", format!("MTP head attached: {n} tensors from {p}")),
            Err(e) => ipc::log("info", format!("MTP head unavailable from {p}: {e}")),
        }
    }
    let model = Arc::new(base_model);
    let mut slow = None;
    let gpu = if std::env::var("LMX_CPU").is_ok() {
        None
    } else {
        let probe = crate::hw::probe();
        match probe.compute_gpu().map(|g| (g.index, g.usable_vram_bytes())) {
            Some((i, full)) => {
                let step: u64 = 384 << 20;
                let mut cut: u64 = 0;
                loop {
                    let budget = full.saturating_sub(cut);
                    let retry = cut < 3 * step;
                    match GpuModel::load(Arc::clone(&model), i, context, budget, tdir.is_some()) {
                        Ok(mut g) => {
                            ipc::log("info", format!("GPU: {:.2} GB in VRAM, {} expert cache slots, budget {:.2} GB, context {context}, df_ck {}", g.g.vram_used as f64 / 1e9, g.cached_experts().1, budget as f64 / 1e9, g.df_ck));
                            if let Some(dir) = &tdir {
                                let (v0, s0) = (g.g.vram_used, g.g.slack());
                                match g.attach_drafter(dir) {
                                    Ok(()) => {
                                        active = true;
                                        let used = g.g.vram_used.saturating_sub(v0) + s0.saturating_sub(g.g.slack());
                                        ipc::log("info", format!("turbo drafter loaded from {} ({:.0} MB VRAM; total {:.2} GB)", dir.display(), used as f64 / 1e6, g.g.vram_used as f64 / 1e9))
                                    }
                                    Err(e) if retry && e.contains("allocat") => {
                                        ipc::log("info", format!("turbo drafter did not fit ({e}), reloading with a smaller expert cache"));
                                        drop(g);
                                        cut += step;
                                        continue;
                                    }
                                    Err(e) => ipc::log("info", format!("turbo drafter unavailable: {e}")),
                                }
                            }
                            if let Some(v) = read_usage(&usage_path, model.cfg.n_layer, model.cfg.n_expert) {
                                g.set_usage(&v);
                            }
                            let (slots_used, slots_total) = g.cached_experts();
                            crate::telemetry::set_engine(id, used.as_deref(), context, active, &g.g.name, g.g.vram_used, budget, slots_used, slots_total);
                            model.mark_random();
                            break Some(GpuState { fit: Fit::new(), pool: crate::ngpool::NgramPool::from_env(), model: g, live: None, snap: None, base: None, trail: None, stop: None, mtp_broken: false });
                        }
                        Err(e) if retry && e.contains("allocat") => {
                            ipc::log("info", format!("GPU load did not fit ({e}), retrying with a smaller expert cache"));
                            cut += step;
                        }
                        Err(e) => {
                            ipc::log("info", format!("GPU path unavailable: {e}"));
                            slow = Some(e);
                            break None;
                        }
                    }
                }
            }
            None => {
                slow = Some("no dedicated graphics card with Vulkan was found".into());
                None
            }
        }
    };
    Ok((Engine { model: Some(model), gpu: std::sync::Mutex::new(gpu), tok, usage_path, turbo: active, slow }, used))
}

pub const PREFILL_SWAPS_PER_TOKEN: usize = 4;
/// Expert swaps allowed per prefill token. Default `4` keeps the existing
/// traffic; `LMX_PREFILL_SWAPS=0.5` halves it (the old traffic mostly
/// prefetched experts the chunk never used), `0` turns prefill swapping off
/// (counts still decay, decode swapping is untouched — it goes through
/// `swap_most`).
fn prefill_swaps(tokens: usize) -> usize {
    static PER: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let per = *PER.get_or_init(|| envf("LMX_PREFILL_SWAPS", PREFILL_SWAPS_PER_TOKEN as f32, 0.0, 64.0));
    (per * tokens as f32).round() as usize
}

/// Plain tokens the drafter is kept away from at the start of a turn. Default
/// `3` preserves the existing cooldown; `LMX_COOL0=1` shortens it.
fn cool0() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| envi("LMX_COOL0", 3, 64))
}

/// `no_tools` bans tool tokens but can still use the drafter because the
/// verify applies the same bans. Default off preserves the old gate;
/// `LMX_TURBO_NOTOOLS=1` enables the drafter on tool-free turns.
fn turbo_notools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LMX_TURBO_NOTOOLS").map(|v| v != "0").unwrap_or(false))
}

#[allow(dead_code)]
#[derive(Clone)]
pub struct GenParams {
    pub effort: Effort,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    pub think_limit: usize,
    pub no_tools: bool,
    pub act_first: bool,
    pub twice: bool,
    pub early: bool,
    pub refused: Vec<String>,
    pub place: Option<std::path::PathBuf>,
    pub copy_ahead: bool,
    pub summary: bool,
    pub fold: bool,
    pub plain: bool,
    pub tools: bool,
    pub real: bool,
    pub client_tools: Option<Arc<str>>,
}

impl GenParams {
    pub fn for_effort(effort: Effort, max_tokens: usize) -> GenParams {
        if effort == Effort::Off {
            GenParams { effort, temp: 0.7, top_k: 20, top_p: 0.8, max_tokens, think_limit: 0, no_tools: false, act_first: false, twice: false, early: false, refused: Vec::new(), place: None, copy_ahead: false, summary: false, fold: false, plain: false, tools: false, real: false, client_tools: None }
        } else {
            GenParams { effort, temp: 1.0, top_k: 20, top_p: 0.95, max_tokens, think_limit: 0, no_tools: false, act_first: false, twice: false, early: false, refused: Vec::new(), place: None, copy_ahead: false, summary: false, fold: false, plain: false, tools: false, real: false, client_tools: None }
        }
    }
}

fn run(gpu: &mut Option<GpuState>, cpu: &model::Model, s: &mut model::Session, ts: &[u32], want: bool, swaps: usize) -> Option<Vec<f32>> {
    match gpu.as_mut() {
        Some(st) => st.feed(ts, want, swaps).unwrap_or_else(|e| {
            ipc::log("error", format!("GPU forward failed: {e}"));
            None
        }),
        None => {
            let mut r = None;
            for (i, &t) in ts.iter().enumerate() {
                r = cpu.forward(s, t, want && i + 1 == ts.len());
            }
            r
        }
    }
}

#[allow(dead_code)]
struct Turn {
    text: String,
    reasoning: String,
    calls: Vec<tokenizer::ToolCall>,
    client: Option<(Vec<tokenizer::ToolCall>, bool)>,
    n: usize,
    cancelled: bool,
    full: bool,
    prompt: usize,
    reused: usize,
    ttft_ms: f64,
    secs: f64,
}

/// Copy-check scan window in tokens. Default `0` scans the whole history;
/// `LMX_COPY_WIN=8192` limits the scan to the recent tail (scanning a 100K
/// prompt for every token of a tool call costs more than the copy saves).

fn parts(tok: &tokenizer::Tokenizer, messages: &[ChatMessage], tools: Option<&str>, wrote: usize) -> Json {
    let size = |s: &str| if s.is_empty() { 0 } else { tok.encode(s).len() };
    let (mut system, mut calls, mut chat) = (0, 0, wrote);
    for m in messages {
        let n = size(&m.content) + size(&m.reasoning);
        match m.role.as_str() {
            "system" => system += n,
            "tool" => calls += n,
            _ => chat += n,
        }
        calls += m.tool_calls.iter().map(|c| size(&c.name) + c.args.iter().map(|a| size(&a.0) + size(&a.1)).sum::<usize>()).sum::<usize>();
    }
    Json::obj().set("system", system).set("tools", tools.map(size).unwrap_or(0)).set("calls", calls).set("chat", chat)
}

fn done_json(t: &Turn, total_n: usize, secs: f64, ttft: f64) -> Json {
    Json::obj()
        .set("tokens", total_n)
        .set("context_full", t.full)
        .set("context_used", t.prompt + t.n)
        .set("ttft_ms", ttft)
        .set("tok_s", if total_n > 1 { (total_n - 1) as f64 / secs.max(1e-9) } else { 0.0 })
        .set("prompt_tokens", t.prompt)
        .set("prefilled_tokens", t.reused)
}

fn client_done(done: Json, text: &str, calls: &[tokenizer::ToolCall], cut: bool) -> Json {
    let pair = |a: &(String, String)| Json::Arr(vec![Json::from(&a.0), Json::from(&a.1)]);
    let calls: Vec<Json> = calls.iter().map(|c| Json::obj().set("name", &c.name).set("args", c.args.iter().map(pair).collect::<Vec<_>>())).collect();
    done.set("calls", calls).set("text", text).set("cut", cut)
}

fn client_params(params: &mut GenParams) -> Option<Arc<str>> {
    let tools = params.client_tools.clone()?;
    params.tools = true;
    params.no_tools = false;
    params.plain = false;
    Some(tools)
}

fn plain_note(engine: &Engine, effort: Effort, plain: bool) -> String {
    if effort == Effort::Off && engine.tok.style != tokenizer::ChatStyle::Qwen4 {
        format!("{} {}", DIRECT, if plain { PLAIN } else { "" }).trim_end().to_string()
    } else {
        PLAIN.to_string()
    }
}

fn plain_base(engine: &Engine, effort: Effort) -> Vec<u32> {
    tokenizer::chat_prompt_full(&engine.tok, &[ChatMessage::new("system", &plain_note(engine, effort, true))], effort, None, false).unwrap_or_default()
}

pub fn generate(engine: Arc<Engine>, id: String, mut messages: Vec<ChatMessage>, mut params: GenParams, cancel: Arc<AtomicBool>) {
    let _perf = crate::os::perf_hold();
    let client = client_params(&mut params);
    let noted = params.plain || params.effort == Effort::Off && engine.tok.style != tokenizer::ChatStyle::Qwen4;
    if noted {
        messages.insert(0, ChatMessage::new("system", &plain_note(&engine, params.effort, params.plain)));
    }
    let mut style_at = usize::MAX;
    if !(client.is_some() && engine.tok.lfm_tools) {
        style_at = noted as usize;
        messages.insert(noted as usize, ChatMessage::new("system", STYLE));
    }
    let mut ids = match tokenizer::chat_prompt_with(&engine.tok, &messages, params.effort, client.as_deref()) {
        Ok(ids) => ids,
        Err(e) => {
            ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
            return;
        }
    };
    if params.summary {
        tokenizer::close_think(&engine.tok, &mut ids);
        params.effort = Effort::Off;
    }
    let base = if noted {
        plain_base(&engine, params.effort)
    } else {
        // Cache the fixed tools/effort header, our style system message, and the client's leading
        // system messages (OpenCode's big system prompt) as a reusable KV/state base. Fall back to
        // the header-only base if the client system message is not a prefix of the full prompt.
        let mut bn = if style_at == 0 { 1 } else { 0 };
        if style_at == 0 {
            while bn < messages.len() && (messages[bn].role == "system" || messages[bn].role == "developer") {
                bn += 1;
            }
        }
        let full = tokenizer::chat_prompt_full(&engine.tok, &messages[..bn], params.effort, client.as_deref(), false).unwrap_or_default();
        if bn > 1 && !ids.starts_with(&full) {
            tokenizer::chat_prompt_full(&engine.tok, &messages[..1], params.effort, client.as_deref(), false).unwrap_or_default()
        } else {
            full
        }
    };
    let base_len = if ids.starts_with(&base) { base.len() } else { 0 };
    if std::env::var("LMX_APIDBG").is_ok() {
        ipc::log("info", format!("api prompt {} tokens, cached base {} tokens, effort {}", ids.len(), base_len, params.effort.as_str()));
    }
    match run_turn(&engine, &id, &ids, &params, &cancel, base_len) {
        Ok(t) => {
            crate::telemetry::request_done(t.n, t.secs, t.cancelled);
            let done = Json::obj().set("type", "done").set("id", &id).set("cancelled", t.cancelled).set("stats", done_json(&t, t.n, t.secs, t.ttft_ms).set("parts", parts(&engine.tok, &messages, client.as_deref(), t.n)));
            ipc::send(&match &t.client {
                Some((calls, cut)) => client_done(done, &t.text, calls, *cut),
                None => done,
            });
        }
        Err(e) => {
            crate::telemetry::request_failed(&e);
            ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
        }
    }
}
