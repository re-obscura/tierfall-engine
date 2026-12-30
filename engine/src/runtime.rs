use crate::gguf;
use crate::gmodel::{GSession, GpuModel};
use crate::ipc;
use crate::json::Json;
use crate::model;
use crate::tokenizer::{self, ChatMessage, Effort, StreamDecoder};
use crate::tools;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub struct Engine {
    pub model: Option<Arc<model::Model>>,
    pub gpu: std::sync::Mutex<Option<GpuState>>,
    pub tok: tokenizer::Tokenizer,
    usage_path: PathBuf,
    pub turbo: bool,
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

pub(crate) struct Fit {
    seen: [f32; 12],
    right: [f32; 12],
    n: f32,
    t: f32,
    nn: f32,
    nt: f32,
    steps: f32,
    /// Consecutive confidence-gate refusals; every 64th of them runs anyway so
    /// the low bin keeps being measured instead of frozen.
    skip: u32,
    /// Calibrated acceptance chance of the last position measured by the gate;
    /// used by the optional cheap pre-gate before paying for `draft_cands`.
    prev_chance: f32,
    /// Consecutive pre-gate skips since the last drafter measurement.
    pre_skip: u32,
}

impl Fit {
    pub(crate) fn new() -> Fit {
        let mut right = [0f32; 12];
        for (i, r) in right.iter_mut().enumerate() {
            *r = 4.0 * ((i as f32 + 0.5) / 12.0).powf(0.6);
        }
        Fit { seen: [4.0; 12], right, n: 6.0, t: 0.08, nn: 0.0, nt: 0.0, steps: 0.0, skip: 0, prev_chance: 1.0, pre_skip: 0 }
    }

    /// Optional cheap gate run before `draft_cands` (LMX_DPRE). Once the gate
    /// has measured a low-confidence position, nearby positions are likely to
    /// be low-confidence too, so skip up to `max_skip` drafter head calls and
    /// probe one anyway to keep the estimate live. Skipping a spec attempt
    /// falls through to the exact plain step, so output tokens are unchanged.
    fn pre_gate(&mut self, gate: f32, max_skip: u32) -> bool {
        if gate <= 0.0 || max_skip == 0 {
            self.pre_skip = 0;
            return false;
        }
        if self.prev_chance >= gate {
            self.pre_skip = 0;
            return false;
        }
        if self.pre_skip < max_skip {
            self.pre_skip += 1;
            return true;
        }
        self.pre_skip = 0;
        false
    }

    fn chance(&self, p: f32) -> f32 {
        let b = ((p * 12.0) as usize).min(11);
        self.right[b] / self.seen[b]
    }

    fn learn(&mut self, sure: &[f32], tried: usize, acc: usize) {
        for (i, p) in sure.iter().enumerate().take(tried.min(acc + 1)) {
            let b = ((p * 12.0) as usize).min(11);
            self.seen[b] = self.seen[b] * 0.99 + 1.0;
            self.right[b] = self.right[b] * 0.99 + if i < acc { 1.0 } else { 0.0 };
        }
    }

    fn time(&mut self, n: usize, dt: f32) {
        self.steps += 1.0;
        let a = (1.0 / self.steps).max(0.05);
        let (dn, dd) = (n as f32 - self.n, dt - self.t);
        self.n += a * dn;
        self.t += a * dd;
        self.nn = (1.0 - a) * (self.nn + a * dn * dn);
        self.nt = (1.0 - a) * (self.nt + a * dn * dd);
    }

    fn cost(&self, n: usize) -> f32 {
        let b = ((self.nt + 0.08 * self.t) / (self.nn + 1.0)).clamp(0.02 * self.t, 0.15 * self.t);
        (self.t + b * (n as f32 - self.n)).max(0.2 * self.t)
    }

    pub(crate) fn conf_k(&self, sure: &[f32], most: usize, conf: f32) -> usize {
        let mut cum = 1.0f32;
        let mut out = 0usize;
        for i in 0..most.min(sure.len()) {
            cum *= self.chance(sure[i]).max(1e-3);
            if cum < conf {
                return i.max(1);
            }
            out = i + 1;
        }
        out
    }

    fn many(&self, sure: &[f32], most: usize, spent: f32) -> usize {
        let (mut cum, mut words, mut best) = (1f32, 1f32, (0f32, 1usize));
        for (i, p) in sure.iter().enumerate().take(most.max(1)) {
            cum *= self.chance(*p);
            words += cum;
            let r = words / (spent + self.cost(i + 2));
            if r > best.0 {
                best = (r, i + 1);
            }
        }
        best.1
    }
}

fn env_dconf() -> Option<f32> {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_DCONF").ok().and_then(|v| v.parse::<f32>().ok()).filter(|x| x.is_finite() && *x > 0.0))
}

fn env_dmax() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_DMAX").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v.clamp(1, 7)))
}

/// Number of cheap pre-gate spec skips after a gate refusal (0 = off).
fn env_dpre() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| envi("LMX_DPRE", 0, 64) as u32)
}

/// Count gate-skip attempts in the speculative rate used by cooldown (0 = off).
fn env_dgrate() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_DGRATE").ok().map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")).unwrap_or(false))
}

/// Native MTP speculative decoding in the API path (env-gated, default off).
fn mtp_api_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("LMX_MTP_API").ok().as_deref() {
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"),
        None => false,
    })
}

/// Greedy verify can read argmax tokens from the GPU instead of copying full
/// logits. Default on; "0"/"false"/"off" restores the old verify+sample path.
fn env_verify_argmax() -> bool {
    match std::env::var("LMX_VERIFY_ARGMAX").ok().as_deref() {
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"),
        None => true,
    }
}

/// Native MTP phase timing (env-gated `LMX_MTP_STATS=1`, default off).
fn mtp_stats_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_MTP_STATS").is_ok())
}

/// Accumulated nanoseconds/counts for `spec_mtp_once`, read as a per-request
/// delta at the end of `turn_once` so no logging runs in the hot loop.
struct MtpStats {
    draft_ns: AtomicU64,
    draft_calls: AtomicU64,
    verify_ns: AtomicU64,
    rollback_ns: AtomicU64,
    restore_ns: AtomicU64,
    catchup_ns: AtomicU64,
    save_ns: AtomicU64,
    maintain_ns: AtomicU64,
    verifies: AtomicU64,
    offered: AtomicU64,
    accepted: AtomicU64,
}

impl MtpStats {
    const fn new() -> Self {
        Self {
            draft_ns: AtomicU64::new(0),
            draft_calls: AtomicU64::new(0),
            verify_ns: AtomicU64::new(0),
            rollback_ns: AtomicU64::new(0),
            restore_ns: AtomicU64::new(0),
            catchup_ns: AtomicU64::new(0),
            save_ns: AtomicU64::new(0),
            maintain_ns: AtomicU64::new(0),
            verifies: AtomicU64::new(0),
            offered: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> [u64; 11] {
        [
            self.draft_ns.load(Ordering::Relaxed),
            self.draft_calls.load(Ordering::Relaxed),
            self.verify_ns.load(Ordering::Relaxed),
            self.rollback_ns.load(Ordering::Relaxed),
            self.restore_ns.load(Ordering::Relaxed),
            self.catchup_ns.load(Ordering::Relaxed),
            self.save_ns.load(Ordering::Relaxed),
            self.maintain_ns.load(Ordering::Relaxed),
            self.verifies.load(Ordering::Relaxed),
            self.offered.load(Ordering::Relaxed),
            self.accepted.load(Ordering::Relaxed),
        ]
    }
}

static MTP_STATS: MtpStats = MtpStats::new();

fn mtp_stats_add(cell: &AtomicU64, t: Instant) {
    cell.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn envf(name: &str, dflt: f32, lo: f32, hi: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(dflt).clamp(lo, hi)
}

fn envi(name: &str, dflt: usize, hi: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(dflt).min(hi)
}

fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

fn sum_of(b: &[u8]) -> u64 {
    b.chunks(8).fold(b.len() as u64, |h, c| {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        mix(h, u64::from_le_bytes(w))
    })
}

pub struct GpuState {
    fit: Fit,
    pool: crate::ngpool::NgramPool,
    pub model: GpuModel,
    live: Option<(GSession, Vec<u32>)>,
    snap: Option<(GSession, Vec<u32>)>,
    base: Option<(GSession, Vec<u32>)>,
    trail: Option<(GSession, Vec<u32>)>,
    stop: Option<Arc<AtomicBool>>,
    mtp_broken: bool,
}

const TRAIL: usize = 32;
const STOPPED: &str = "stopped";

impl GpuState {
    fn tread(&mut self) {
        let Some((s, c)) = &self.live else { return };
        let from = self.trail.as_ref().or(self.snap.as_ref()).map(|t| t.1.len()).unwrap_or(0);
        if c.len() >= from + TRAIL && self.model.leave_trail() {
            self.trail = Some((s.clone(), c.clone()));
        }
    }

    fn stopped(&self) -> bool {
        self.stop.as_ref().map(|s| s.load(Ordering::Relaxed)).unwrap_or(false)
    }

    fn sync_pool(&mut self) {
        if !self.pool.enabled() || self.pool.w() <= 0.0 {
            return;
        }
        self.pool.reset();
        if let Some((_, c)) = &self.live {
            self.pool.observe_many(c);
        }
    }

    fn prepare(&mut self, ids: &[u32]) -> Result<usize, String> {
        let r = self.prepare_raw(ids)?;
        self.sync_pool();
        Ok(r)
    }

    fn prepare_raw(&mut self, ids: &[u32]) -> Result<usize, String> {
        let usable = |c: &[u32]| c.len() < ids.len() && ids.starts_with(c);
        if let Some((_, c)) = &self.live {
            if usable(c) {
                let n = c.len();
                self.keep(n, ids);
                return Ok(n);
            }
        }
        if let Some((s, c)) = self.snap.clone() {
            if usable(&c) {
                self.live = None;
                self.model.restore()?;
                let n = c.len();
                self.live = Some((s, c));
                self.keep(n, ids);
                return Ok(n);
            }
        }
        if let Some((s, c)) = self.base.clone() {
            if usable(&c) {
                self.live = None;
                self.model.restore_base()?;
                let n = c.len();
                self.live = Some((s, c));
                self.keep(n, ids);
                return Ok(n);
            }
        }
        self.live = None;
        self.snap = None;
        self.base = None;
        let s = self.model.session()?;
        self.live = Some((s, Vec::new()));
        Ok(0)
    }

    fn keep(&mut self, from: usize, ids: &[u32]) {
        let ok = |t: &[u32]| t.len() <= from || ids.starts_with(t);
        if self.snap.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.snap = None;
        }
        if self.base.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.base = None;
        }
    }

    fn has_base(&self, prefix: &[u32]) -> bool {
        self.base.as_ref().map(|(_, c)| c.as_slice() == prefix).unwrap_or(false)
    }

    fn mark_base(&mut self) -> Result<(), String> {
        self.model.snapshot_base()?;
        self.base = self.live.clone();
        Ok(())
    }

    fn start_file(&self, dir: &Path, ids: &[u32]) -> (PathBuf, u64) {
        let key = ids.iter().map(|&t| t as u64).chain(self.model.shape(ids.len())).fold(1, mix);
        (dir.with_file_name(format!("start-{key:016x}.bin")), key)
    }

    fn open_start(&mut self, file: &Path, key: u64, ids: &[u32]) -> Result<(), String> {
        let b = std::fs::read(file).map_err(|e| e.to_string())?;
        let w = |i: usize| b.get(8 * i..8 * i + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap())).unwrap_or(0);
        if b.len() < 16 || w(0) != key || w(1) != sum_of(&b[16..]) {
            return Err("the saved start is damaged".into());
        }
        self.live = None;
        self.snap = None;
        self.base = None;
        let s = self.model.unpack(&b[16..])?;
        self.live = Some((s, ids.to_vec()));
        self.sync_pool();
        self.mark_base()
    }

    fn save_start(&mut self, file: &Path, key: u64) -> Result<(), String> {
        let s = self.base.as_ref().ok_or("nothing to save")?.0.clone();
        let data = self.model.pack(&s)?;
        let mut b = Vec::with_capacity(data.len() + 16);
        b.extend_from_slice(&key.to_le_bytes());
        b.extend_from_slice(&sum_of(&data).to_le_bytes());
        b.extend_from_slice(&data);
        let tmp = file.with_extension("tmp");
        std::fs::write(&tmp, &b).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, file).map_err(|e| e.to_string())
    }

    fn again(&mut self) -> Result<(), String> {
        let c = self.live.take().map(|l| l.1).ok_or("no active session")?;
        let from = match self.trail.clone().filter(|(_, t)| c.starts_with(t)) {
            Some((s, t)) => {
                self.model.follow_trail()?;
                let n = t.len();
                self.live = Some((s, t));
                self.sync_pool();
                n
            }
            None => {
                let mut probe = c.clone();
                probe.push(0);
                self.prepare(&probe)?
            }
        };
        let chunk = self.model.prefill_chunk();
        self.model.careful = true;
        let r = c[from..].chunks(chunk).try_for_each(|ch| if self.stopped() { Err(STOPPED.to_string()) } else { self.feed_once(ch, false, 0).map(|_| ()) });
        self.model.careful = false;
        if r.is_ok() {
            self.sync_pool();
        }
        r
    }

    fn feed(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
        match self.feed_once(toks, want, swaps) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.feed_once(toks, want, swaps)
            }
            r => r,
        }
    }

    fn spec(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64, bans: &[u32], gate: f32) -> Result<Option<(Vec<u32>, u32)>, String> {
        if self.fit.pre_gate(gate, env_dpre()) {
            return Ok(None);
        }
        match self.spec_once(anchor, k, params, rng, bans, gate) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.spec_once(anchor, k, params, rng, bans, gate)
            }
            r => r,
        }
    }

    fn feed_once(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
        let pos0 = self.live.as_ref().ok_or("no active session")?.0.pos;
        let r = {
            let (s, _) = self.live.as_mut().ok_or("no active session")?;
            match self.model.forward_batch(s, toks, want) {
                Ok(r) => r,
                Err(e) => {
                    if e != crate::gmodel::LATE {
                        self.live = None;
                    }
                    return Err(e);
                }
            }
        };
        // Keep the native MTP layer-KV and last target hidden row aligned with
        // every target forward (prefill chunks, plain steps, replay, helpers).
        if self.model.mtp && !self.mtp_broken {
            if let Err(e) = self.model.mtp_fill_chunk(toks, pos0) {
                if e != crate::gmodel::LATE {
                    self.live = None;
                }
                return Err(e);
            }
        }
        let (_, c) = self.live.as_mut().ok_or("no active session")?;
        c.extend_from_slice(toks);
        let pool_on = self.pool.enabled() && self.pool.w() > 0.0;
        if pool_on {
            self.pool.observe_many(toks);
        }
        if let Err(e) = self.model.maintain_n(toks.len(), swaps) {
            self.live = None;
            return Err(e);
        }
        Ok(r)
    }

    fn spec_once(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64, bans: &[u32], gate: f32) -> Result<Option<(Vec<u32>, u32)>, String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let greedy = params.temp <= 0.0;
        let td = Instant::now();
        let (mut cands, hp) = self.model.draft_cands(anchor, s.pos)?;
        let spent = td.elapsed().as_secs_f64();
        let dr = self.model.drafter.as_ref().ok_or("no drafter")?;
        // The proposal has to live in the same restricted space the plain path
        // samples from, or a banned token could win the verify. A position left
        // without any candidate ends the draft; `hp` stays aligned because only
        // a tail of `cands` is dropped.
        if !bans.is_empty() {
            let mut cut = cands.len();
            for (i, cs) in cands.iter_mut().enumerate() {
                cs.retain(|&(id, _)| !bans.contains(&id));
                if cs.is_empty() {
                    cut = i;
                    break;
                }
            }
            cands.truncate(cut);
        }
        if cands.is_empty() {
            return Ok(None);
        }
        // A first token the drafter is unsure about buys nothing: the verify can
        // accept it for one token at best. Take the exact plain step instead,
        // but keep sampling that bin every 64th refusal so the estimate behind
        // the gate cannot go stale. Draw with the live `rng` so a passing gate
        // can reuse row 0's sample, and restore `rng` on refusal before the
        // ngram pool observes `anchor`, so a refused verify leaves both intact.
        let gate0: Option<(u32, Vec<(u32, f32)>, f32)> = if gate > 0.0 {
            let hp0: &[f32] = if dr.sel { hp.get(0..dr.cfg.rank).unwrap_or(&[]) } else { &[] };
            let saved_rng = *rng;
            let (mut tv, mut qv) = dr.walk_sample(anchor, &cands[..1], hp0, if greedy { 0.0 } else { params.temp }, params.top_p, rng);
            let t0 = tv.pop().unwrap_or(cands[0][0].0);
            let q0 = qv.pop().unwrap_or_default();
            let s0 = dr.sure(anchor, &cands[..1], hp0, &[t0]).into_iter().next().unwrap_or(0.0);
            let chance0 = self.fit.chance(s0);
            self.fit.prev_chance = chance0;
            if chance0 < gate {
                self.fit.skip += 1;
                if self.fit.skip < 64 {
                    *rng = saved_rng;
                    return Ok(None);
                }
                self.fit.skip = 0;
            }
            Some((t0, q0, s0))
        } else {
            None
        };
        let pool_on = self.pool.enabled() && self.pool.w() > 0.0;
        let k_lim = k.min(cands.len());
        let g: Vec<u32> = if pool_on {
            self.pool.observe(anchor);
            self.pool.draft(anchor, k_lim)
        } else {
            Vec::new()
        };
        let w = self.pool.w();
        let (mut ng_tok, mut ng_w, mut applied) = if pool_on {
            (vec![None; cands.len()], vec![0.0; cands.len()], Vec::new())
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let d;
        let qs;
        let sure;
        if !pool_on {
            if let (false, Some((t0, q0, s0))) = (greedy, gate0) {
                let rank = dr.cfg.rank;
                let mut dd = Vec::with_capacity(cands.len());
                let mut qq: Vec<Vec<(u32, f32)>> = Vec::with_capacity(cands.len());
                dd.push(t0);
                qq.push(q0);
                let mut prev = t0;
                for e in 1..cands.len() {
                    let hp_slice: &[f32] = if dr.sel { hp.get(e * rank..e * rank + rank).unwrap_or(&[]) } else { &[] };
                    let (mut tv, mut qv) = dr.walk_sample(prev, &cands[e..e + 1], hp_slice, params.temp, params.top_p, rng);
                    let t_d = tv.pop().unwrap_or(cands[e][0].0);
                    qq.push(qv.pop().unwrap_or_default());
                    dd.push(t_d);
                    prev = t_d;
                }
                let mut ss = Vec::with_capacity(cands.len());
                ss.push(s0);
                ss.extend(dr.sure_rows(t0, &cands[1..], &hp, &dd[1..], 1));
                sure = ss;
                d = dd;
                qs = qq;
            } else {
                let (dd, qq) = if greedy { (dr.walk(anchor, &cands, &hp, true), Vec::new()) } else { dr.walk_sample(anchor, &cands, &hp, params.temp, params.top_p, rng) };
                sure = dr.sure(anchor, &cands, &hp, &dd);
                d = dd;
                qs = qq;
            }
        } else if greedy {
            let mut dd = dr.walk(anchor, &cands, &hp, true);
            sure = dr.sure(anchor, &cands, &hp, &dd);
            for e in 0..g.len().min(dd.len()).min(k_lim) {
                if g[e] != dd[e] {
                    let long_match = self.pool.match_len(e) as usize >= self.pool.n_match();
                    if sure.get(e).copied().unwrap_or(0.0) >= self.pool.min_sure() || long_match {
                        dd[e] = g[e];
                        ng_tok[e] = Some(g[e]);
                        ng_w[e] = 1.0;
                        applied.push(e);
                    }
                }
            }
            d = dd;
            qs = Vec::new();
        } else {
            let mut dd = Vec::with_capacity(cands.len());
            let mut qq: Vec<Vec<(u32, f32)>> = Vec::with_capacity(cands.len());
            let mut ss = Vec::with_capacity(cands.len());
            let rank = dr.cfg.rank;
            let mut prev = anchor;
            for e in 0..cands.len() {
                let hp_slice: &[f32] = if dr.sel { hp.get(e * rank..e * rank + rank).unwrap_or(&[]) } else { &[] };
                let (mut tv, mut qv) = dr.walk_sample(prev, &cands[e..e + 1], hp_slice, params.temp, params.top_p, rng);
                let t_d = tv.pop().unwrap_or(cands[e][0].0);
                let q_t = qv.pop().unwrap_or_default();
                let s_e = dr.sure(prev, &cands[e..e + 1], hp_slice, &[t_d]).into_iter().next().unwrap_or(0.0);
                let mut tok = t_d;
                if e < k_lim && e < g.len() && g[e] != t_d {
                    let long_match = self.pool.match_len(e) as usize >= self.pool.n_match();
                    if s_e >= self.pool.min_sure() || long_match {
                        if model::uniform(rng) < w {
                            tok = g[e];
                            ng_tok[e] = Some(g[e]);
                            ng_w[e] = w;
                            applied.push(e);
                        }
                    }
                }
                dd.push(tok);
                qq.push(q_t);
                ss.push(s_e);
                prev = tok;
            }
            d = dd;
            qs = qq;
            sure = ss;
        }
        let mut k = self.fit.many(&sure, k.min(d.len()), spent as f32);
        if let Some(dc) = env_dconf() {
            if !d.is_empty() && k > 0 {
                k = k.min(self.fit.conf_k(&sure, k.min(d.len()), dc)).max(1);
            }
        }
        if let Some(dm) = env_dmax() {
            k = k.min(dm);
        }
        let mut toks = Vec::with_capacity(k + 1);
        toks.push(anchor);
        toks.extend_from_slice(&d[..k]);
        let before = s.clone();
        let (plain, easy) = (self.model.prot, self.model.easy);
        if easy < plain {
            self.model.prots = (0..8).map(|t| (if t < k && self.fit.chance(sure[t]) >= 0.92 { easy } else { plain } as u32) << (4 * t)).sum();
        }
        let tv = Instant::now();
        // In the greedy path with no bans, the verify only needs the argmax of
        // each row: dmax.comp on the GPU returns k+1 u32 instead of copying
        // (k+1)*vocab floats to the CPU. LMX_VERIFY_ARGMAX=0 keeps the old path.
        let (acc, next) = if greedy && bans.is_empty() && env_verify_argmax() {
            let r = self.model.forward_verify_argmax(s, &toks);
            self.model.prots = self.model.prots_all(plain);
            let t = match r {
                Ok(v) => v,
                Err(e) => {
                    if e != crate::gmodel::LATE {
                        self.live = None;
                    }
                    return Err(e);
                }
            };
            greedy_accept(&t, &d, k)
        } else {
            let r = self.model.verify(s, &toks);
            self.model.prots = self.model.prots_all(plain);
            let lg = match r {
                Ok(v) => v,
                Err(e) => {
                    if e != crate::gmodel::LATE {
                        self.live = None;
                    }
                    return Err(e);
                }
            };
            let mut acc = 0;
            let next = loop {
                let row = lg.row(acc);
                if acc == k {
                    break draw_but(row, bans, params.temp, params.top_k, params.top_p, rng);
                }
                if greedy {
                    let t = draw_but(row, bans, params.temp, params.top_k, params.top_p, rng);
                    if t == d[acc] {
                        acc += 1;
                        continue;
                    }
                    break t;
                }
                let p = dist_but(row, bans, params.temp, params.top_k, params.top_p);
                let ng = ng_tok[acc];
                let we = ng_w[acc];
                match crate::ngpool::mix_accept(&p, &qs[acc], ng, we, d[acc], rng) {
                    None => {
                        acc += 1;
                        continue;
                    }
                    Some(t) => break t,
                }
            };
            (acc, next)
        };
        if acc < k {
            self.model.rollback_to(s, &before, &toks, acc)?;
        }
        c.extend_from_slice(&toks[..=acc]);
        self.model.maintain_n(acc + 1, 3)?;
        if pool_on {
            self.pool.observe_many(&toks[1..acc + 1]);
            for &e in &applied {
                if e < k {
                    self.pool.record(e < acc);
                }
            }
        }
        self.fit.learn(&sure, k, acc);
        self.fit.time(k + 1, tv.elapsed().as_secs_f32());
        Ok(Some((d[..acc].to_vec(), next)))
    }

    /// Native MTP draft + target verify for the greedy path, retrying once on LATE.
    fn spec_mtp(&mut self, anchor: u32, k: usize, params: &GenParams, stops: &[u32], bans: &[u32], rng: &mut u64) -> Result<Option<(Vec<u32>, u32)>, String> {
        match self.spec_mtp_once(anchor, k, params, stops, bans, rng) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.spec_mtp_once(anchor, k, params, stops, bans, rng)
            }
            r => r,
        }
    }

    fn spec_mtp_once(&mut self, anchor: u32, k: usize, params: &GenParams, stops: &[u32], bans: &[u32], rng: &mut u64) -> Result<Option<(Vec<u32>, u32)>, String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let nmax = envi("LMX_MTP_N", 2, 7).max(1);
        let reach = k.min(nmax).min(self.model.ck_cap);
        if reach == 0 {
            return Ok(None);
        }
        let q = s.pos;
        let mut drafts: Vec<u32> = Vec::with_capacity(reach);
        let mut qdists: Vec<Vec<(u32, f32)>> = Vec::new();
        let stats = mtp_stats_on();
        let greedy = params.temp <= 0.0;
        if !greedy {
            qdists.reserve(reach);
        }
        let mut tok = anchor;
        let mut draft_steps = 0u64;
        let td = stats.then(Instant::now);
        for i in 0..reach {
            draft_steps += 1;
            let r = if i == 0 { self.model.mtp_draft_prev(tok, q) } else { self.model.mtp_draft_chain(tok, q + i) };
            let lg = match r {
                Ok(lg) => lg,
                Err(e) => {
                    // Target state is still untouched at this point: stop MTP,
                    // mark it broken, and let the plain step below serve the turn.
                    ipc::log("error", format!("MTP draft failed: {e}"));
                    self.mtp_broken = true;
                    return Ok(None);
                }
            };
            let d = if greedy {
                match argmax_but(&lg, bans) { Some(d) => d, None => break }
            } else {
                let qd = dist_but(&lg, bans, params.temp, params.top_k, params.top_p);
                if qd.is_empty() {
                    break;
                }
                let d = model::draw(&qd, rng);
                qdists.push(qd);
                d
            };
            drafts.push(d);
            tok = d;
            if stops.contains(&d) {
                break;
            }
        }
        if let Some(t) = td {
            mtp_stats_add(&MTP_STATS.draft_ns, t);
            MTP_STATS.draft_calls.fetch_add(draft_steps, Ordering::Relaxed);
        }
        if drafts.is_empty() {
            return Ok(None);
        }
        let mut toks = Vec::with_capacity(1 + drafts.len());
        toks.push(anchor);
        toks.extend_from_slice(&drafts);
        let before = s.clone();
        let tv = stats.then(Instant::now);
        // In the greedy path with no bans the verify only needs the argmax of
        // each row (same dmax fast path as `spec_once`): LMX_VERIFY_ARGMAX=0
        // keeps the old full-logits verify + CPU scan.
        let fast = greedy && bans.is_empty() && env_verify_argmax();
        let (acc, next) = if fast {
            let t = match self.model.forward_verify_argmax(s, &toks) {
                Ok(v) => v,
                Err(e) => {
                    if e != crate::gmodel::LATE {
                        self.live = None;
                    }
                    return Err(e);
                }
            };
            greedy_accept(&t, &drafts, drafts.len())
        } else {
            let lg = match self.model.forward_verify(s, &toks, false) {
                Ok(v) => v,
                Err(e) => {
                    if e != crate::gmodel::LATE {
                        self.live = None;
                    }
                    return Err(e);
                }
            };
            if let Some(t) = tv {
                mtp_stats_add(&MTP_STATS.verify_ns, t);
            }
            let vocab = self.model.cpu.cfg.vocab;
            if greedy {
                let mut acc = 0usize;
                let next = loop {
                    let row = &lg[acc * vocab..(acc + 1) * vocab];
                    let t = draw_but(row, bans, params.temp, params.top_k, params.top_p, rng);
                    if acc < drafts.len() && t == drafts[acc] {
                        acc += 1;
                        continue;
                    }
                    break t;
                };
                (acc, next)
            } else {
                let mut acc = 0usize;
                let next = loop {
                    let row = &lg[acc * vocab..(acc + 1) * vocab];
                    if acc == drafts.len() {
                        break draw_but(row, bans, params.temp, params.top_k, params.top_p, rng);
                    }
                    let p = dist_but(row, bans, params.temp, params.top_k, params.top_p);
                    match crate::ngpool::mix_accept(&p, &qdists[acc], None, 0.0, drafts[acc], rng) {
                        None => {
                            acc += 1;
                            continue;
                        }
                        Some(t) => break t,
                    }
                };
                (acc, next)
            }
        };
        if let Some(t) = tv {
            if fast {
                mtp_stats_add(&MTP_STATS.verify_ns, t);
            }
            MTP_STATS.verifies.fetch_add(1, Ordering::Relaxed);
            MTP_STATS.offered.fetch_add(drafts.len() as u64, Ordering::Relaxed);
            MTP_STATS.accepted.fetch_add(acc as u64, Ordering::Relaxed);
        }
        if acc < drafts.len() {
            let t = stats.then(Instant::now);
            if let Err(e) = self.model.rollback_to(s, &before, &toks, acc) {
                self.live = None;
                return Err(e);
            }
            if let Some(t) = t {
                mtp_stats_add(&MTP_STATS.rollback_ns, t);
            }
        }
        let t = stats.then(Instant::now);
        self.model.mtp_restore_ik();
        if let Some(t) = t {
            mtp_stats_add(&MTP_STATS.restore_ns, t);
        }
        if acc > 0 {
            let t = stats.then(Instant::now);
            if let Err(e) = self.model.mtp_fill_catchup(&drafts[..acc], q + 1) {
                self.live = None;
                return Err(e);
            }
            if let Some(t) = t {
                mtp_stats_add(&MTP_STATS.catchup_ns, t);
            }
        }
        let t = stats.then(Instant::now);
        self.model.mtp_save_hprev_from_x(acc);
        if let Some(t) = t {
            mtp_stats_add(&MTP_STATS.save_ns, t);
        }
        let t = stats.then(Instant::now);
        if let Err(e) = self.model.maintain_n(acc + 1, 3) {
            self.live = None;
            return Err(e);
        }
        if let Some(t) = t {
            mtp_stats_add(&MTP_STATS.maintain_ns, t);
        }
        c.extend_from_slice(&toks[..=acc]);
        Ok(Some((drafts[..acc].to_vec(), next)))
    }

    fn check(&mut self, anchor: u32, guess: &[u32], params: &GenParams, rng: &mut u64, bans: &[u32]) -> Result<(Vec<u32>, u32), String> {
        match self.check_once(anchor, guess, params, rng, bans) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.check_once(anchor, guess, params, rng, bans)
            }
            r => r,
        }
    }

    fn check_once(&mut self, anchor: u32, guess: &[u32], params: &GenParams, rng: &mut u64, bans: &[u32]) -> Result<(Vec<u32>, u32), String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let mut toks = Vec::with_capacity(guess.len() + 1);
        toks.push(anchor);
        toks.extend_from_slice(guess);
        let mtp_sync = self.model.mtp && !self.mtp_broken;
        if mtp_sync {
            // forward_verify's checkpoint rollback restores every state buffer,
            // including the MTP layer's partial indexer block, which the target
            // layers never update. Save the real prefix state first.
            self.model.mtp_save_ik();
        }
        let before = s.clone();
        let lg = match self.model.forward_verify(s, &toks, false) {
            Ok(v) => v,
            Err(e) => {
                if e != crate::gmodel::LATE {
                    self.live = None;
                }
                return Err(e);
            }
        };
        let vocab = lg.len() / toks.len();
        let mut acc = 0;
        let next = loop {
            let t = draw_but(&lg[acc * vocab..(acc + 1) * vocab], bans, params.temp, params.top_k, params.top_p, rng);
            if acc == guess.len() || t != guess[acc] {
                break t;
            }
            acc += 1;
        };
        if acc < guess.len() {
            if let Err(e) = self.model.rollback_to(s, &before, &toks, acc) {
                self.live = None;
                return Err(e);
            }
        }
        if mtp_sync {
            self.model.mtp_restore_ik();
            if let Err(e) = self.model.mtp_fill_chunk(&toks[..=acc], before.pos) {
                self.live = None;
                return Err(e);
            }
        }
        c.extend_from_slice(&toks[..=acc]);
        if let Err(e) = self.model.maintain_n(acc + 1, 3) {
            self.live = None;
            return Err(e);
        }
        let pool_on = self.pool.enabled() && self.pool.w() > 0.0;
        if pool_on {
            self.pool.observe_many(&toks[..=acc]);
        }
        Ok((guess[..acc].to_vec(), next))
    }

    fn mark(&mut self) -> Result<(), String> {
        self.snap = None;
        self.model.snapshot()?;
        self.snap = self.live.clone();
        Ok(())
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
    rd.flatten().map(|e| e.path()).find(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).map(|n| n == "turbo").unwrap_or(false)).and_then(ok)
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
    let mtp_path = if mtp_api { std::env::var("LMX_MTP").ok().filter(|p| !p.is_empty()) } else { None };
    let tdir = if turbo && mtp_path.is_none() { drafter_dir(id) } else { None };
    let mut active = false;
    let path = find_variant(id, prefer).ok_or(format!("{id} is not downloaded yet"))?;
    let used = variant_at(id, &path);
    ipc::log("info", format!("loading {}", path.display()));
    let usage_path = path.parent().map(|p| p.join("expert-usage.bin")).unwrap_or_else(|| PathBuf::from("expert-usage.bin"));
    let head = gguf::Gguf::open(&path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&head)?;
    let mut base_model = model::Model::load(Path::new(&path), threads)?;
    if let Some(p) = &mtp_path {
        let n = base_model.attach(Path::new(p))?;
        ipc::log("info", format!("MTP head attached: {n} tensors from {p}"));
    } else if mtp_api {
        ipc::log("info", "LMX_MTP_API=1 but LMX_MTP is not set; MTP disabled");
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
    pub name: bool,
    pub real: bool,
    pub client_tools: Option<Arc<str>>,
}

impl GenParams {
    pub fn for_effort(effort: Effort, max_tokens: usize) -> GenParams {
        if effort == Effort::Off {
            GenParams { effort, temp: 0.7, top_k: 20, top_p: 0.8, max_tokens, think_limit: 0, no_tools: false, act_first: false, twice: false, early: false, refused: Vec::new(), place: None, copy_ahead: false, summary: false, fold: false, plain: false, tools: false, name: false, real: false, client_tools: None }
        } else {
            GenParams { effort, temp: 1.0, top_k: 20, top_p: 0.95, max_tokens, think_limit: 0, no_tools: false, act_first: false, twice: false, early: false, refused: Vec::new(), place: None, copy_ahead: false, summary: false, fold: false, plain: false, tools: false, name: false, real: false, client_tools: None }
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

pub enum AgentMsg {
    Decision { call: String, allow: bool, always: bool },
    Output { call: String, ok: bool, text: String, title: Option<String>, model: Option<String>, path: Option<String>, added: usize, removed: usize },
    Answer { call: String, text: String },
}

impl AgentMsg {
    fn call(&self) -> &str {
        match self {
            AgentMsg::Decision { call, .. } | AgentMsg::Output { call, .. } | AgentMsg::Answer { call, .. } => call,
        }
    }
}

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
fn copy_win() -> usize {
    static WIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIN.get_or_init(|| std::env::var("LMX_COPY_WIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0))
}

fn seen_before(all: &[u32], most: usize) -> Vec<u32> {
    seen_before_win(all, most, copy_win())
}

fn seen_before_win(all: &[u32], most: usize, win: usize) -> Vec<u32> {
    let n = all.len();
    let lo = if win == 0 { 0 } else { n.saturating_sub(win) };
    for len in [4usize, 3, 2] {
        if n <= len {
            continue;
        }
        let tail = &all[n - len..];
        if let Some(j) = (lo..n - len).rev().find(|&j| &all[j..j + len] == tail) {
            return all[j + len..(j + len + most).min(n)].to_vec();
        }
    }
    Vec::new()
}

/// Acceptance on argmax-only verify output: `t` holds the argmax of each of the
/// k+1 verify rows and `d` holds the k drafted tokens. Counts the longest
/// matching prefix (at most k) and takes the next token from row `acc`.
fn greedy_accept(t: &[u32], d: &[u32], k: usize) -> (usize, u32) {
    let mut acc = 0;
    while acc < k && t[acc] == d[acc] {
        acc += 1;
    }
    (acc, t[acc])
}

fn argmax_but(lg: &[f32], bans: &[u32]) -> Option<u32> {
    let mut best = f32::NEG_INFINITY;
    let mut bi = None;
    for (i, &v) in lg.iter().enumerate() {
        if v > best && !bans.contains(&(i as u32)) {
            best = v;
            bi = Some(i as u32);
        }
    }
    bi
}

/// One exact draw from the model restricted to `bans` — what `pick` does on the
/// plain path, so the speculative paths can never emit a token the plain path
/// would refuse.
fn draw_but(lg: &[f32], bans: &[u32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    if bans.iter().all(|&b| b as usize >= lg.len()) {
        model::sample(lg, temp, top_k, top_p, rng)
    } else {
        model::sample_but(lg, bans, temp, top_k, top_p, rng)
    }
}

/// The distribution `draw_but` draws from, as a list of (token, probability).
/// The rejection step in `spec_once` needs the probabilities themselves, not a
/// single draw. Banned tokens are moved to `-inf` before the top-k cut, which
/// selects exactly the same set in the same order as `sample_but`'s
/// "top-k + bans, retain, truncate" and therefore the same distribution.
fn dist_but(lg: &[f32], bans: &[u32], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f32)> {
    if bans.iter().all(|&b| b as usize >= lg.len()) {
        return model::sample_dist(lg, temp, top_k, top_p);
    }
    let mut m = lg.to_vec();
    for &b in bans {
        if (b as usize) < m.len() {
            m[b as usize] = f32::NEG_INFINITY;
        }
    }
    model::sample_dist(&m, temp, top_k, top_p)
}

fn spare(limit: usize, params: &GenParams) -> usize {
    if params.fold { (limit / 6).min(1800) } else { 0 }
}

fn least(limit: usize, params: &GenParams) -> usize {
    if params.fold { (limit / 16).clamp(16, 500) } else { 16 }
}

fn filled(id: &str, n: usize) -> Turn {
    ipc::send(&Json::obj().set("type", "gen_start").set("id", id).set("prompt_tokens", n).set("prefilled_tokens", n));
    Turn { text: String::new(), reasoning: String::new(), calls: Vec::new(), client: None, n: 0, cancelled: false, full: true, prompt: n, reused: n, ttft_ms: 0.0, secs: 0.0 }
}

fn context_of(engine: &Engine) -> usize {
    engine.gpu.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|st| st.model.max_t).unwrap_or(32768)
}

fn shorter(text: String, most: usize) -> String {
    let n = text.chars().count();
    if n <= most {
        return text;
    }
    let head: String = text.chars().take(most * 7 / 10).collect();
    let tail: String = text.chars().skip(n - most / 5).collect();
    format!("{head}\n[{} characters left out here because the chat is small. Read a part of it with offset and limit if you need it.]\n{tail}", n - head.chars().count() - tail.chars().count())
}

fn too_long(n: usize, limit: usize) -> String {
    format!("This chat is {n} tokens long, which is more than the context length of {limit} tokens. Compact the chat, raise the context length, or start a new chat.")
}

fn seed(start: &Instant) -> u64 {
    (start.elapsed().as_nanos() as u64) ^ 0x9E37_79B9_7F4A_7C15 ^ (std::process::id() as u64) << 32
}

fn about_users(tok: &tokenizer::Tokenizer, ids: &[u32]) -> bool {
    let tail = tok.decode(&ids[ids.len().saturating_sub(1500)..]);
    let from = ["<｜User｜>", "<|im_start|>user\n", "<|user|>", "<|turn>user\n", "<|start|>user"].iter().filter_map(|m| tail.rfind(m).map(|i| i + m.len())).max().unwrap_or(0);
    let ask = tail[from..].rsplit("</tool_result>").next().unwrap_or("").to_lowercase();
    ask.split_whitespace().filter(|w| !w.contains(['/', '\\'])).any(|w| w.contains("user")) || ask.contains("用户")
}

fn tidy_name(s: &str) -> Option<String> {
    let edge = |c: char| c.is_whitespace() || "\"'“”„‘’`*#_-".contains(c);
    let mut line = s.lines().map(str::trim).find(|l| !l.is_empty())?.trim_matches(edge);
    for p in ["name:", "title:", "chat name:", "chat title:"] {
        if line.is_char_boundary(p.len()) && line[..p.len()].eq_ignore_ascii_case(p) {
            line = line[p.len()..].trim_matches(edge);
        }
    }
    let line = line.trim_end_matches(['.', ':', ',', ';', '!']).split_whitespace().collect::<Vec<_>>();
    let name = line.join(" ");
    let low = name.to_lowercase();
    let odd = name.contains(['<', '{', '`', '|']) || ["okay", "the user", "i ", "i'", "sure", "here "].iter().any(|p| low.starts_with(p));
    (!odd && !line.is_empty() && line.len() <= 9 && name.chars().count() <= 64).then_some(name)
}

fn think_of_name(engine: &Engine, messages: &[ChatMessage], effort: Effort, tools: Option<&str>, base_len: usize, stop: Box<dyn Fn() -> bool + Send>) -> Result<Option<String>, String> {
    const MOST: usize = 16;
    let tok = &engine.tok;
    let before = tokenizer::chat_prompt_full(tok, messages, effort, tools, false)?.len();
    let mut asked = messages.to_vec();
    asked.push(ChatMessage::new("user", tools::NAME_ASK));
    let mut ids = tokenizer::chat_prompt_full(tok, &asked, effort, tools, true)?;
    tokenizer::close_think(tok, &mut ids);
    if before >= ids.len() || ids.len() + 2 * MOST > context_of(engine) {
        return Ok(None);
    }
    let ends: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|user|>", "<turn|>", "<｜User｜>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
    let mut said = Vec::new();
    let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = g.as_mut() else { return Ok(None) };
    let mut from = st.prepare(&ids)?;
    let chunk = st.model.prefill_chunk();
    let base = if base_len > from && base_len < before && !st.has_base(&ids[..base_len]) { base_len } else { from };
    for (to, whole) in [(base, false), (before.max(base), true)] {
        for ch in ids[from..to].chunks(chunk) {
            if stop() {
                return Ok(None);
            }
            st.feed(ch, false, prefill_swaps(ch.len()))?;
        }
        if whole {
            st.mark()?;
        } else if to > from {
            st.mark_base()?;
        }
        from = to;
    }
    let mut lg = None;
    for ch in ids[from..].chunks(chunk) {
        lg = st.feed(ch, true, 3)?;
    }
    while let Some(t) = lg.as_ref().map(|l| model::argmax(l)).filter(|t| said.len() < MOST && !ends.contains(t)) {
        said.push(t);
        lg = st.feed(&[t], true, 3)?;
    }
    Ok(tidy_name(&tok.decode(&said)))
}

fn name_chat(engine: &Engine, id: &str, messages: &[ChatMessage], effort: Effort, tools: Option<&str>, base_len: usize, stop: Box<dyn Fn() -> bool + Send>) {
    match think_of_name(engine, messages, effort, tools, base_len, stop) {
        Ok(Some(name)) => ipc::send(&Json::obj().set("type", "title").set("id", id).set("text", name)),
        Ok(None) => {}
        Err(e) => ipc::log("info", format!("the chat got no name: {e}")),
    }
}

fn stop_with(cancel: &Arc<AtomicBool>) -> Box<dyn Fn() -> bool + Send> {
    let c = Arc::clone(cancel);
    Box::new(move || c.load(Ordering::Relaxed))
}

fn weary(lg: &[f32], heard: &[bool]) -> Vec<f32> {
    lg.iter().enumerate().map(|(i, x)| if !heard.get(i).copied().unwrap_or(false) { *x } else if *x > 0.0 { x / 1.05 } else { x * 1.05 }).collect()
}

fn redo(id: &str) {
    ipc::send(&Json::obj().set("type", "tokens").set("id", id).set("text", "").set("count", 0usize).set("think", false).set("redo", true));
}

fn run_turn(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &Arc<AtomicBool>, base_len: usize) -> Result<Turn, String> {
    let mut leads = Vec::new();
    loop {
        match turn_once(engine, id, ids, params, cancel, base_len, &leads)? {
            Ok(t) => return Ok(t),
            Err(lead) => {
                redo(id);
                leads.push(lead);
            }
        }
    }
}

fn turn_once(engine: &Engine, id: &str, ids: &[u32], params: &GenParams, cancel: &Arc<AtomicBool>, base_len: usize, leads: &[u32]) -> Result<Result<Turn, u32>, String> {
    let own;
    let params = if engine.tok.lfm_tools {
        own = GenParams { temp: 0.2, top_k: 80, top_p: 1.0, ..params.clone() };
        &own
    } else {
        params
    };
    let tok = &engine.tok;
    let cpu = engine.model.as_deref().ok_or("no model is loaded")?;
    let mtp0 = if mtp_stats_on() { Some(MTP_STATS.snapshot()) } else { None };
    let start = Instant::now();
    let mut gpu_guard = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = gpu_guard.as_ref() {
        crate::telemetry::cache_base(st.model.hits, st.model.misses, st.model.swaps);
    }
    let mut max_tokens = params.max_tokens;
    if let Some(limit) = gpu_guard.as_ref().map(|st| st.model.max_t) {
        let keep = spare(limit, params);
        if ids.len() + least(limit, params) + keep > limit {
            return if params.fold { Ok(Ok(filled(id, ids.len()))) } else { Err(too_long(ids.len(), limit)) };
        }
        max_tokens = max_tokens.min(limit - ids.len() - 8 - keep);
    }
    let mut s = cpu.session();
    let reused = match gpu_guard.as_mut() {
        Some(st) => {
            st.mtp_broken = false;
            st.prepare(ids).unwrap_or_else(|e| {
                ipc::log("error", format!("GPU session failed: {e}"));
                0
            })
        }
        None => 0,
    };
    ipc::send(&Json::obj().set("type", "gen_start").set("id", id).set("prompt_tokens", ids.len()).set("prefilled_tokens", reused));
    crate::telemetry::request_started(ids.len(), reused, params.effort.as_str());
    let mut logits = None;
    let mut cancelled = false;
    let chunk = gpu_guard.as_ref().map(|st| st.model.prefill_chunk()).unwrap_or(1);
    let end = ids.len() - 1;
    let split = if base_len > reused && base_len <= end && gpu_guard.as_ref().map(|st| !st.has_base(&ids[..base_len])).unwrap_or(false) { base_len } else { reused };
    let hold = tok.reply_at(ids).filter(|h| *h > split && ids.len() - h <= chunk).unwrap_or(end);
    let near = reused > 0 && hold - reused <= 300;
    let save = |g: &mut Option<GpuState>| {
        if let Some(Err(e)) = g.as_mut().map(|st| st.mark()) {
            ipc::log("error", format!("GPU snapshot failed: {e}"));
        }
    };
    if near {
        save(&mut gpu_guard);
    }
    let mut done = reused;
    let long = ids.len() - reused > 32;
    for (a, b) in [(reused, split), (split, hold)] {
        for ch in ids[a..b].chunks(chunk) {
            if long {
                ipc::send(&Json::obj().set("type", "gen_progress").set("id", id).set("read", done).set("total", ids.len()));
            }
            done += ch.len();
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            run(&mut gpu_guard, cpu, &mut s, ch, false, prefill_swaps(ch.len()));
            crate::telemetry::prefill_progress(done.min(ids.len()));
        }
        if a == reused && split > reused && !cancelled {
            if let Some(st) = gpu_guard.as_mut() {
                if let Err(e) = st.mark_base() {
                    ipc::log("error", format!("GPU base snapshot failed: {e}"));
                }
            }
        }
    }
    if !cancelled {
        if !near {
            save(&mut gpu_guard);
        }
        let hold_ch = &ids[hold..];
        logits = run(&mut gpu_guard, cpu, &mut s, hold_ch, true, 3);
        crate::telemetry::prefill_progress(ids.len());
    }
    let ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
    if let Some(st) = gpu_guard.as_mut() {
        if std::env::var("LMX_PROF").is_ok() {
            if let Some(r) = st.model.g.prof_report() {
                ipc::log("info", format!("prefill profile:\n{r}"));
            }
        }
        st.model.reset_timers();
    }
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>", "<|user|>", "<|observation|>", "<turn|>"].iter().filter_map(|t| tok.special(t)).chain(Some(tok.eos)).collect();
    if let Some(st) = gpu_guard.as_mut() {
        st.pool.set_stops(&stops);
    }
    let mut rng = seed(&start);
    let first = Instant::now();
    crate::telemetry::decode_started(ttft_ms);
    let mut out = Out::new(id, tok, params, ids);
    if !out.thinking {
        out.said.extend(out.think_end);
    }
    let has_df = gpu_guard.as_ref().map(|st| st.model.drafter.is_some()).unwrap_or(false);
    let has_mtp = gpu_guard.as_ref().map(|st| st.model.mtp).unwrap_or(false);
    let (mut ema, mut cool) = (3.0f32, if has_df || (has_mtp && params.temp > 0.0) { cool0() } else { 0 });
    let (mut rate_s, mut rate_p, mut tries) = (0f64, 0f64, 0usize);
    // One probe step halfway through a cooldown: if spec recovered while the
    // plain steps were running, leave the cooldown instead of serving it out.
    let mut probe = false;
    let mut probe_in = 0usize;
    let mut skip_n = 0u32;
    let mut warm_n = 0u32;
    let gate = envf("LMX_GATE", 0.0, 0.0, 1.0);
    let margin = envf("LMX_RATE_MARGIN", 0.0, 0.0, 0.95) as f64;
    let coolmax = envi("LMX_COOLMAX", 96, 96);
    // LMX_COOL=0 disables the spec->plain cooldown entirely; LMX_COOL_REST
    // changes the first cooldown length (default 8).
    let cool_on = std::env::var("LMX_COOL").map(|v| !matches!(v.as_str(), "0" | "false" | "off")).unwrap_or(true);
    let cool_rest = envi("LMX_COOL_REST", 8, 1);
    let mut rest = cool_rest;
    let (mut cool_trig, mut probes, mut probe_ok) = (0u32, 0u32, 0u32);
    if let Some(st) = gpu_guard.as_mut() {
        st.model.writing = true;
        st.trail = None;
        st.stop = Some(Arc::clone(cancel));
    }
    let mut bans: Vec<u32> = Vec::new();
    if out.quiet {
        bans.extend(out.think_start);
    }
    if params.no_tools {
        bans.extend(tok.special("<tool_call>"));
        bans.extend(tok.special("<|tool_call_start|>"));
    }
    let early: Vec<u32> = bans.iter().chain(leads).copied().collect();
    let pick = |lg: &[f32], rng: &mut u64, first: bool| -> u32 {
        if first && !leads.is_empty() {
            return draw_but(lg, &early, params.temp, params.top_k, params.top_p, rng);
        }
        draw_but(lg, &bans, params.temp, params.top_k, params.top_p, rng)
    };
    let has_df = has_df && (!params.no_tools || turbo_notools());
    let think_limit = params.think_limit;
    let think_cut = if out.harmony.is_none() && think_limit > 0 { out.think_end } else { None };
    let mut heard: Vec<bool> = Vec::new();
    if tok.lfm_tools {
        heard.resize(tok.vocab_size(), false);
        ids.iter().for_each(|t| heard[*t as usize] = true);
        logits = logits.map(|l| weary(&l, &heard));
    }
    let mut next = logits.as_ref().map(|lg| pick(lg, &mut rng, true));
    let watch = leads.len() < 3 && !params.summary && !params.act_first && !about_users(tok, ids);
    let mut strayed = None;
    if let (true, true, Some(tc)) = (params.act_first, next.is_some(), out.tc.0) {
        let mut lead = vec![tc];
        if !out.lfm {
            lead.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
        }
        let end = lead.pop();
        if !lead.is_empty() {
            for &t in &lead {
                out.push(t);
            }
            run(&mut gpu_guard, cpu, &mut s, &lead, false, 3);
        }
        next = end;
    }
    let mut written: Vec<u32> = if params.copy_ahead && has_df { ids.to_vec() } else { Vec::new() };
    let (mut spec_n, mut spec_tok, mut copy_n, mut copy_tok) = (0u32, 0u32, 0u32, 0u32);
    let mut ng_stats = (0u64, 0u64, 0usize);
    if let (false, Some(tc)) = (written.is_empty(), out.call.as_ref().and(out.tc.0)) {
        written.push(tc);
        if !out.lfm {
            written.extend(tok.encode("\n<function=computer>\n<parameter=action>\n"));
            written.pop();
        }
    }
    'gen: while !cancelled && out.n < max_tokens {
        if watch && out.strays(params.plain) {
            break;
        }
        let Some(mut t) = next else { break };
        if let Some(te) = think_cut {
            if out.thinking && out.think_n >= think_limit {
                t = te;
            }
        }
        if stops.contains(&t) {
            break;
        }
        out.push(t);
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let left = max_tokens - out.n;
        if left == 0 {
            break;
        }
        if let Some(st) = gpu_guard.as_mut() {
            st.tread();
        }
        if !written.is_empty() {
            written.push(t);
            let guess_max = gpu_guard.as_ref().map(|st| if has_mtp { st.model.ck_cap } else { st.model.df_ck }).unwrap_or(crate::gmodel::DF_CK_DEFAULT);
            let guess = if out.call.is_some() { seen_before(&written, left.min(guess_max)) } else { Vec::new() };
            if guess.len() >= 2 {
                match gpu_guard.as_mut().unwrap().check(t, &guess, params, &mut rng, &bans) {
                    Ok((acc, nt)) => {
                        copy_n += 1;
                        copy_tok += acc.len() as u32 + 1;
                        for &a in &acc {
                            if stops.contains(&a) {
                                break 'gen;
                            }
                            out.push(a);
                            written.push(a);
                        }
                        next = Some(nt);
                    }
                    Err(e) => {
                        ipc::log("error", format!("GPU forward failed: {e}"));
                        next = None;
                    }
                }
                continue;
            }
        }
        if has_mtp && written.is_empty() && (params.temp <= 0.0 || cool == 0 || probe) {
            let st = gpu_guard.as_mut().unwrap();
            if !st.mtp_broken {
                let k = left.min(st.model.ck_cap);
                let was_probe = probe;
                probe = false;
                let ts = Instant::now();
                let done = st.spec_mtp(t, k, params, &stops, &bans, &mut rng);
                let dt = ts.elapsed().as_secs_f64();
                match done {
                    Ok(Some((acc, nt))) => {
                        spec_n += 1;
                        spec_tok += acc.len() as u32 + 1;
                        crate::telemetry::spec_progress(spec_n, spec_tok);
                        if params.temp > 0.0 {
                            let r = (acc.len() + 1) as f64 / dt.max(1e-6);
                            rate_s = if tries == 0 { 0.5 * r + 0.6 * rate_p } else { 0.8 * rate_s + 0.2 * r };
                            tries += 1;
                            if was_probe {
                                probes += 1;
                                if rate_p == 0.0 || r >= rate_p * (1.0 - margin) {
                                    probe_ok += 1;
                                    cool = 0;
                                    rest = cool_rest;
                                    tries = 0;
                                }
                            } else if cool_on && tries >= 3 && rate_p > 0.0 && rate_s < rate_p * (1.0 - margin) {
                                cool_trig += 1;
                                cool = rest;
                                probe_in = rest / 2;
                                rest = (rest * 2).min(coolmax);
                                tries = 0;
                            } else if tries >= 6 {
                                rest = cool_rest;
                            }
                        }
                        for &a in &acc {
                            if stops.contains(&a) {
                                break 'gen;
                            }
                            out.push(a);
                        }
                        next = Some(nt);
                        continue;
                    }
                    Ok(None) => {
                        if was_probe {
                            probe = true;
                        }
                    }
                    Err(e) => {
                        ipc::log("error", format!("MTP spec failed: {e}"));
                        st.mtp_broken = true;
                        next = None;
                        continue;
                    }
                }
            }
        }
        if has_df && (cool == 0 || probe) {
            let st = gpu_guard.as_mut().unwrap();
            static DFK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let k = left.min(*DFK.get_or_init(|| std::env::var("LMX_DFK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(7).clamp(1, 7))).min(st.model.df_ck);
            let was_probe = probe;
            probe = false;
            let ts = Instant::now();
            let done = st.spec(t, k, params, &mut rng, &bans, gate);
            let dt = ts.elapsed().as_secs_f64();
            match done {
                Ok(Some((acc, nt))) => {
                    spec_n += 1;
                    spec_tok += acc.len() as u32 + 1;
                    crate::telemetry::spec_progress(spec_n, spec_tok);
                    ema = 0.7 * ema + 0.3 * acc.len() as f32;
                    let r = (acc.len() + 1) as f64 / dt.max(1e-6);
                    rate_s = if tries == 0 { 0.5 * r + 0.6 * rate_p } else { 0.8 * rate_s + 0.2 * r };
                    tries += 1;
                    if was_probe {
                        probes += 1;
                        // Half a cooldown later spec is back to plain speed: stop
                        // serving the rest of it. Otherwise finish it as planned.
                        if rate_p == 0.0 || r >= rate_p * (1.0 - margin) {
                            probe_ok += 1;
                            cool = 0;
                            rest = cool_rest;
                            tries = 0;
                        }
                    } else if cool_on && tries >= 3 && rate_p > 0.0 && rate_s < rate_p * (1.0 - margin) {
                        cool_trig += 1;
                        cool = rest;
                        probe_in = rest / 2;
                        rest = (rest * 2).min(coolmax);
                        tries = 0;
                    } else if tries >= 6 {
                        rest = cool_rest;
                    }
                    for &a in &acc {
                        if stops.contains(&a) {
                            break 'gen;
                        }
                        out.push(a);
                        if !written.is_empty() {
                            written.push(a);
                        }
                    }
                    next = Some(nt);
                }
                // The confidence gate (or cheap pre-gate): no verify worth
                // paying for, the plain step below produces the exact token
                // instead. Without LMX_DGRATE the paid drafter head is missing
                // from `rate_s`, making spec look faster than it is.
                Ok(None) => {
                    skip_n += 1;
                    if env_dgrate() {
                        let r = 1.0 / dt.max(1e-6);
                        rate_s = if tries == 0 { 0.5 * r + 0.6 * rate_p } else { 0.8 * rate_s + 0.2 * r };
                        tries += 1;
                    }
                }
                Err(e) => {
                    ipc::log("error", format!("GPU forward failed: {e}"));
                    next = None;
                    continue;
                }
            }
            continue;
        }
        let ts = Instant::now();
        let mut lg = run(&mut gpu_guard, cpu, &mut s, &[t], true, 3);
        if !heard.is_empty() {
            heard[t as usize] = true;
            lg = lg.map(|l| weary(&l, &heard));
        }
        let dt = ts.elapsed().as_secs_f64();
        rate_p = if rate_p == 0.0 { 1.0 / dt.max(1e-6) } else { 0.8 * rate_p + 0.2 / dt.max(1e-6) };
        next = lg.as_ref().map(|lg| pick(lg, &mut rng, out.raw.trim().is_empty()));
        if cool > 0 {
            cool -= 1;
            warm_n += 1;
            if cool == 0 {
                ema = ema.max(1.5);
                probe = false;
                probe_in = 0;
            } else if probe_in > 0 {
                probe_in -= 1;
                if probe_in == 0 {
                    probe = true;
                }
            }
        }
    }
    cancelled |= cancel.load(Ordering::Relaxed);
    if watch && !cancelled && out.strays(params.plain) {
        strayed = out.lead();
    }
    if let Some(st) = gpu_guard.as_mut() {
        st.model.writing = false;
        st.trail = None;
        st.stop = None;
        if st.model.mtp && st.mtp_broken {
            st.live = None;
            st.snap = None;
            st.base = None;
            st.mtp_broken = false;
        }
        let (su, stt) = st.model.cached_experts();
        crate::telemetry::cache_end(st.model.hits, st.model.misses, st.model.swaps, su, stt);
        if let Some(r) = st.model.g.prof_report() {
            ipc::log("info", r);
        }
        if std::env::var("LMX_DECSTATS").is_ok() {
            ipc::log("info", format!("decode stats: {}", st.model.take_stats(out.n as usize)));
        }
        let ps = st.pool.stats();
        ng_stats = (ps.used, ps.acc, ps.len);
        if st.pool.stats_enabled() {
            ipc::log("info", format!("ngram stats: {}/{} pool={} ema={:.2} off={}", ps.used, ps.acc, ps.len, ps.ema, ps.off_left));
        }
    }
    drop(gpu_guard);
    if let Some(lead) = strayed {
        return Ok(Err(lead));
    }
    engine.save_usage();
    out.flush();
    if tok.style == tokenizer::ChatStyle::Qwen4 && !out.thinking && out.call.is_none() {
        tok.remember(&out.reasoning, &out.raw, &out.calls, &out.said);
    }
    let client = out.end();
    let n = out.n;
    if let Some(a) = mtp0 {
        let b = MTP_STATS.snapshot();
        let d: Vec<u64> = (0..a.len()).map(|i| b[i].saturating_sub(a[i])).collect();
        let v = d[8];
        if v > 0 {
            let per_v = |ns: u64| ns as f64 / (v as f64 * 1e6);
            let tok_v = (d[10] + v) as f64 / v as f64;
            let dpp = d[1] as f64 / v as f64;
            let per_draft = if d[1] > 0 { d[0] as f64 / (d[1] as f64 * 1e6) } else { 0.0 };
            ipc::log("info", format!(
                "mtp stats: {v} verifies, {:.2} tok/verify ({} accepted / {} drafted); per verify: draft {:.2} ms ({:.1} drafts, {:.2} ms/draft), verify {:.2} ms, rollback {:.2} ms, restore_ik {:.2} ms, catchup {:.2} ms, save_hprev {:.2} ms, maintain_n {:.2} ms; per token: draft {:.2} ms",
                tok_v, d[10], d[9], per_v(d[0]), dpp, per_draft, per_v(d[2]), per_v(d[3]), per_v(d[4]), per_v(d[5]), per_v(d[6]), per_v(d[7]), per_v(d[0]) / tok_v
            ));
        }
    }
    if std::env::var("LMX_SPEC_STATS").is_ok() {
        let per = |t: u32, k: u32| if k > 0 { t as f64 / k as f64 } else { 0.0 };
        ipc::log("info", format!("spec stats: {spec_n} verifies, {spec_tok} tokens ({:.2}/verify); copy {copy_n} checks, {copy_tok} tokens ({:.2}/check); gate skipped {skip_n}, warm plain {warm_n}; cooldown {cool_trig} probes {probes}/{probe_ok}; total {n} tokens; ng {}/{} pool={}", per(spec_tok, spec_n), per(copy_tok, copy_n), ng_stats.0, ng_stats.1, ng_stats.2));
    }
    Ok(Ok(Turn { text: out.raw, reasoning: out.reasoning, calls: out.calls, client, n, cancelled, full: !cancelled && n >= max_tokens && max_tokens < params.max_tokens, prompt: ids.len(), reused, ttft_ms, secs: first.elapsed().as_secs_f64() }))
}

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

pub static PRIME_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn tool_base(engine: &Engine, effort: Effort, video: bool) -> Result<Vec<u32>, String> {
    let mut base = vec![ChatMessage::new("system", tools::STATIC_PROMPT)];
    if video {
        base.push(ChatMessage::new("system", tools::VIDEO_SKILL));
    }
    tokenizer::chat_prompt_full(&engine.tok, &base, effort, Some(&tools::schema(video)), false)
}

fn plain_note(engine: &Engine, effort: Effort, plain: bool) -> String {
    if effort == Effort::Off && engine.tok.style != tokenizer::ChatStyle::Qwen4 {
        format!("{} {}", tools::DIRECT, if plain { tools::PLAIN } else { "" }).trim_end().to_string()
    } else {
        tools::PLAIN.to_string()
    }
}

fn plain_base(engine: &Engine, effort: Effort) -> Vec<u32> {
    tokenizer::chat_prompt_full(&engine.tok, &[ChatMessage::new("system", &plain_note(engine, effort, true))], effort, None, false).unwrap_or_default()
}

pub fn has_tool_base(_engine: &Engine, _effort: Effort, _video: bool) -> bool {
    true
}

pub fn prime(engine: &Engine, effort: Effort, video: bool) -> Result<bool, String> {
    let ids = tool_base(engine, effort, video)?;
    PRIME_STOP.store(false, Ordering::Relaxed);
    let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = g.as_mut() else { return Ok(false) };
    if st.has_base(&ids) || PRIME_STOP.load(Ordering::Relaxed) {
        return Ok(false);
    }
    let (file, key) = st.start_file(&engine.usage_path, &ids);
    if file.is_file() {
        match st.open_start(&file, key, &ids) {
            Ok(()) => return Ok(true),
            Err(e) => ipc::log("info", format!("saved start not used: {e}")),
        }
    }
    let mut probe = ids.clone();
    probe.push(0);
    let reused = st.prepare(&probe)?;
    let chunk = st.model.prefill_chunk().min(8).max(1);
    for ch in ids[reused.min(ids.len())..].chunks(chunk) {
        if PRIME_STOP.load(Ordering::Relaxed) {
            return Ok(false);
        }
        st.feed(ch, false, prefill_swaps(ch.len()))?;
    }
    st.mark_base()?;
    if let Err(e) = st.save_start(&file, key) {
        ipc::log("info", format!("start not saved: {e}"));
    }
    Ok(true)
}

pub fn settle(engine: &Engine) {
    while WARMING.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let t0 = Instant::now();
    let (mut total, mut begun) = (0, false);
    while !PRIME_STOP.load(Ordering::Relaxed) {
        let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = g.as_mut() else { return };
        if !begun && !st.model.settle_begin() {
            return;
        }
        begun = true;
        let n = st.model.settle_step(8).unwrap_or(0);
        total += n;
        drop(g);
        if n == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(4));
    }
    ipc::log("info", format!("moved {total} experts to match earlier answers in {:.1}s", t0.elapsed().as_secs_f64()));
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
        messages.insert(noted as usize, ChatMessage::new("system", tools::STYLE));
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
    if params.name {
        name_chat(&engine, &id, &messages, params.effort, client.as_deref(), base_len, stop_with(&cancel));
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

fn wait_for(rx: &std::sync::mpsc::Receiver<AgentMsg>, call: &str, cancel: &AtomicBool) -> Option<AgentMsg> {
    wait_until(rx, call, cancel, None)
}

fn wait_until(rx: &std::sync::mpsc::Receiver<AgentMsg>, call: &str, cancel: &AtomicBool, deadline: Option<Instant>) -> Option<AgentMsg> {
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(m) if m.call() == call => return Some(m),
            Ok(_) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::Relaxed) || deadline.map(|d| Instant::now() >= d).unwrap_or(false) {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

fn skip_tool(id: &str, cid: &str, call: &tokenizer::ToolCall, title: &str, model_text: &str) -> tools::ToolOut {
    ipc::send(&Json::obj().set("type", "tool_call").set("id", id).set("call", cid).set("name", call.name.as_str()).set("kind", tools::kind(&call.name)).set("label", tools::label(&call.name)).set("args", args_json(call)));
    ipc::send(&Json::obj().set("type", "tool_result").set("id", id).set("call", cid).set("ok", false).set("title", title).set("detail", "").set("model", model_text).set("ms", 0u64));
    tools::ToolOut::err(title, model_text)
}

fn args_json(c: &tokenizer::ToolCall) -> Json {
    let mut j = Json::obj();
    for (k, v) in c.args.iter().filter(|(k, _)| k != "brief") {
        j.push(k, v.as_str());
    }
    j
}

fn run_tool(id: &str, cid: &str, room: usize, call: &tokenizer::ToolCall, cfg: &tools::AgentCfg, always: &mut std::collections::HashSet<String>, rx: &std::sync::mpsc::Receiver<AgentMsg>, cancel: &AtomicBool, focus: &str) -> tools::ToolOut {
    let base = || Json::obj().set("id", id).set("call", cid).set("name", call.name.as_str()).set("kind", tools::kind(&call.name)).set("label", tools::label(&call.name)).set("args", args_json(call));
    ipc::send(&base().set("type", "tool_call"));
    if tools::needs_approval(call, cfg) && !always.contains(&call.name) {
        ipc::send(&base().set("type", "tool_ask").set("preview", tools::preview(call, cfg)));
        match wait_for(rx, cid, cancel) {
            Some(AgentMsg::Decision { allow: true, always: a, .. }) => {
                if a {
                    always.insert(call.name.clone());
                }
            }
            _ => {
                let o = tools::ToolOut::denied(tools::label(&call.name));
                ipc::send(&Json::obj().set("type", "tool_result").set("id", id).set("call", cid).set("ok", false).set("denied", true).set("title", o.title.as_str()).set("detail", "").set("model", o.model.as_str()));
                return o;
            }
        }
    }
    ipc::send(&Json::obj().set("type", "tool_start").set("id", id).set("call", cid));
    let t0 = Instant::now();
    let out = if call.name == "ask" || call.name == "ask_user" {
        ipc::send(&base().set("type", "tool_question").set("question", tools::arg(call, "question").unwrap_or("")));
        match wait_for(rx, cid, cancel) {
            Some(AgentMsg::Answer { text, .. }) => tools::ToolOut { ok: true, model: format!("The user answered: {text}"), title: "You answered".into(), detail: text, path: None, added: 0, removed: 0 },
            _ => tools::ToolOut::err("No answer", "The user did not answer."),
        }
    } else if tools::is_delegated(call) {
        let doc_path = if call.name == "browser" { None } else { tools::arg(call, "path").map(|p| tools::resolve(cfg, p).display().to_string()) };
        ipc::send(&base().set("type", "tool_exec").set("workspace", cfg.workspace.display().to_string()).set("resolved", doc_path.as_deref()).set("focus", focus).set("room", cfg.room.saturating_sub(400).max(2000)));
        let slow = tools::arg(call, "action").map(|a| a.trim().eq_ignore_ascii_case("download")).unwrap_or(false);
        let limit = if call.name == "video" { 1500 } else if slow { 200 } else { 75 };
        match wait_until(rx, cid, cancel, Some(Instant::now() + std::time::Duration::from_secs(limit))) {
            Some(AgentMsg::Output { ok, text, title, model, path, added, removed, .. }) => {
                let title = title.unwrap_or_else(|| match tools::arg(call, "action").unwrap_or(call.name.as_str()) {
                    "search" | "web_search" => format!("Searched the web for “{}”", tools::arg(call, "query").unwrap_or("")),
                    _ => format!("Opened {}", tools::arg(call, "url").unwrap_or("")),
                });
                let model_text = if text.chars().count() > 6_000 { format!("{}…", &text[..text.char_indices().nth(6_000).map(|x| x.0).unwrap_or(text.len())]) } else { text.clone() };
                let model_text = model.unwrap_or(model_text);
                tools::ToolOut { ok, model: if ok { model_text } else { format!("Error: {text}") }, title, detail: text, path, added, removed }
            }
            _ if cancel.load(Ordering::Relaxed) => tools::ToolOut::err("Stopped", "The action was stopped."),
            _ => tools::ToolOut::err("No response in time", "The browser did not respond in time. Try a different page or answer with what you have."),
        }
    } else {
        tools::run_local(call, cfg)
    };
    let out = tools::ToolOut { model: shorter(out.model, room), ..out };
    ipc::send(
        &Json::obj()
            .set("type", "tool_result")
            .set("id", id)
            .set("call", cid)
            .set("ok", out.ok)
            .set("title", out.title.as_str())
            .set("detail", out.detail.as_str())
            .set("model", out.model.as_str())
            .set("path", out.path.clone())
            .set("added", out.added)
            .set("removed", out.removed)
            .set("ms", t0.elapsed().as_millis() as u64),
    );
    out
}

struct PcGuard(Arc<AtomicBool>, u64);

impl PcGuard {
    fn start(cancel: &Arc<AtomicBool>) -> PcGuard {
        let s = crate::desktop::arm();
        crate::desktop::cursor(s, true);
        let done = Arc::new(AtomicBool::new(false));
        let (c, d) = (Arc::clone(cancel), Arc::clone(&done));
        std::thread::spawn(move || {
            while !d.load(Ordering::Relaxed) && crate::desktop::current(s) {
                if crate::desktop::STOP.load(Ordering::Relaxed) {
                    c.store(true, Ordering::Relaxed);
                }
                if c.load(Ordering::Relaxed) {
                    crate::desktop::STOP.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            if !crate::desktop::current(s) {
                c.store(true, Ordering::Relaxed);
            }
        });
        PcGuard(done, s)
    }
}

impl Drop for PcGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        crate::desktop::cursor(self.1, false);
        crate::desktop::disarm(self.1);
    }
}

fn compact_views(messages: &mut [ChatMessage]) {
    let mark = crate::desktop::MARK;
    let idx: Vec<usize> = messages.iter().enumerate().filter(|(_, m)| m.content.contains(mark)).map(|(i, _)| i).collect();
    if idx.len() < 2 || messages.iter().map(|m| m.content.len()).sum::<usize>() < 40_000 {
        return;
    }
    for &i in &idx[..idx.len() - 1] {
        let c = &messages[i].content;
        let at = c.find(mark).unwrap_or(0);
        let task = c.rfind(PC_TASK).filter(|t| *t > at).map(|t| c[t..].to_string()).unwrap_or_default();
        messages[i].content = format!("{}(older screen, no longer listed)\n{task}", &c[..at]);
    }
}

const PC_TASK: &str = "[Task] ";

struct PcSession {
    key: String,
    messages: Vec<ChatMessage>,
    pending: String,
}

static PC_SESSION: std::sync::Mutex<Option<PcSession>> = std::sync::Mutex::new(None);
const PC_SESSION_CHARS: usize = 16_000;
const STUCK_HINT: usize = 4;
const STUCK_STOP: usize = 12;
const SAME_STOP: usize = 5;
const SAME_SOON: usize = 3;
const ROW_HINT: usize = 5;
const ROW_STOP: usize = 12;
const RECHECK: &str = "[Check] No tool was called in that answer, so nothing on this PC has changed. If a file, an edit, a command or a next step is still open, do it now with a tool call. If not, answer in one short sentence.";

fn outline(c: &tokenizer::ToolCall) -> String {
    format!("{}{:?}", c.name, c.args).chars().filter(|c| !c.is_ascii_digit()).collect()
}

impl PcSession {
    fn open(key: &str, notes: &[ChatMessage]) -> PcSession {
        let view = crate::desktop::look().unwrap_or_else(|e| format!("The screen could not be read: {e}"));
        let mut messages = vec![ChatMessage::new("system", format!("{}\n\n{}", tools::PC_PROMPT, tools::pc_context()))];
        messages.extend(notes.iter().filter(|m| m.role == "system").cloned());
        PcSession { key: key.to_string(), messages, pending: format!("[Screen now] {view}") }
    }

    fn current(key: &str, notes: &[ChatMessage], slot: &mut Option<PcSession>) -> PcSession {
        let size = |s: &PcSession| s.pending.len() + s.messages.iter().skip(1).map(|m| m.content.len()).sum::<usize>();
        match slot.take().filter(|s| !key.is_empty() && s.key == key && size(s) < PC_SESSION_CHARS) {
            Some(mut s) => {
                if let Ok(Some(t)) = crate::desktop::since() {
                    let gap = if s.pending.is_empty() { "" } else { "\n" };
                    s.pending.push_str(&format!("{gap}[Screen changed] {t}"));
                }
                s
            }
            None => PcSession::open(key, notes),
        }
    }

    fn with(&self, rest: &str) -> Vec<ChatMessage> {
        let mut m = self.messages.clone();
        let gap = if self.pending.is_empty() { "" } else { "\n" };
        m.push(ChatMessage::new("user", format!("{}{gap}{rest}", self.pending)));
        m
    }
}

static PRIME_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn pc_prime(engine: &Engine, key: &str, notes: Vec<ChatMessage>, effort: Effort) -> Result<(usize, usize), String> {
    let seq = PRIME_SEQ.fetch_add(1, Ordering::SeqCst) + 1;
    PRIME_STOP.store(false, Ordering::SeqCst);
    let t0 = Instant::now();
    while WARMING.load(Ordering::Relaxed) && t0.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    let tools_json = tools::pc_schema();
    let (a, b, base) = {
        let mut slot = PC_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        let s = PcSession::current(key, &notes, &mut slot);
        let (one, two) = (s.with("[Task] a"), s.with("[Screen changed] b"));
        *slot = Some(s);
        let ids = |m: &[ChatMessage]| tokenizer::chat_prompt_with(&engine.tok, m, effort, Some(&tools_json));
        (ids(&one)?, ids(&two)?, tokenizer::chat_prompt_full(&engine.tok, &one[..1], effort, Some(&tools_json), false)?.len())
    };
    let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let ids = &a[..n];
    let stop = move || PRIME_STOP.load(Ordering::SeqCst) || PRIME_SEQ.load(Ordering::SeqCst) != seq;
    let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = g.as_mut() else { return Ok((0, 0)) };
    if stop() {
        return Ok((0, n));
    }
    let mut probe = ids.to_vec();
    probe.push(0);
    let start = st.prepare(&probe)?;
    let chunk = st.model.prefill_chunk();
    let mut at = start;
    for (end, is_base) in [(base.min(n), true), (n, false)] {
        while at < end {
            if stop() {
                return Ok((at - start, n));
            }
            let to = (at + chunk).min(end);
            st.feed(&ids[at..to], false, prefill_swaps(to - at))?;
            at = to;
        }
        if is_base && start < end {
            st.mark_base()?;
        }
    }
    if start <= base {
        st.mark()?;
    }
    Ok((n - start, n))
}

fn wonders(ask: &str) -> bool {
    let q = ask.trim().to_lowercase();
    ["which", "what", "who", "whose", "where", "when", "why", "how", "did", "does", "do you", "do i", "is", "are", "was", "were", "has", "have", "list", "explain", "tell me", "summarize", "summarise", "describe"].iter().any(|w| q.strip_prefix(w).map(|r| !r.starts_with(|c: char| c.is_alphanumeric())).unwrap_or(false))
}

fn only_said(text: &str) -> bool {
    let t = text.to_lowercase().replace('’', "'");
    let thing = ["file", "folder", "command", "script"].iter().any(|w| t.contains(w)) || t.split('`').skip(1).step_by(2).any(|c| c.len() < 80 && c.contains('.') && !c.contains(char::is_whitespace));
    let did = ["created", "wrote", "written", "saved", "made", "added", "updated", "changed", "edited", "replaced", "renamed", "deleted", "removed", "moved", "ran", "run", "installed"];
    let will = ["create", "write", "save", "make", "add", "update", "change", "edit", "replace", "rename", "delete", "remove", "move", "run", "install", "check", "read", "open"];
    let any = |leads: &[&str], verbs: &[&str]| leads.iter().any(|l| t.match_indices(l).any(|(i, _)| (i == 0 || !t.as_bytes()[i - 1].is_ascii_alphanumeric()) && verbs.contains(&t[i + l.len()..].split(|c: char| !c.is_alphabetic()).next().unwrap_or(""))));
    thing && (any(&["i ", "i've ", "i have "], &did) || any(&["i'll ", "i will ", "let me ", "let me first ", "i'll first "], &will))
}

fn unfinished(engine: &Engine, messages: &[ChatMessage], effort: Effort, tools_json: &str) -> Result<bool, String> {
    let tok = &engine.tok;
    let before = tokenizer::chat_prompt_full(tok, messages, effort, Some(tools_json), false)?.len();
    let mut asked = messages.to_vec();
    asked.push(ChatMessage::new("user", "[Check] In your last message, did you say you are going to do something next that you have not done yet? Answer only yes or no."));
    let mut ids = tokenizer::chat_prompt_with(tok, &asked, effort, Some(tools_json))?;
    tokenizer::close_think(tok, &mut ids);
    let mut g = engine.gpu.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = g.as_mut() else { return Ok(false) };
    if before >= ids.len() || ids.len() + 16 > st.model.max_t {
        return Ok(false);
    }
    let from = st.prepare(&ids)?;
    let chunk = st.model.prefill_chunk();
    if from < before {
        for ch in ids[from..before].chunks(chunk) {
            st.feed(ch, false, 0)?;
        }
        st.mark()?;
    }
    let from = from.max(before);
    let mut logits = None;
    for ch in ids[from..].chunks(chunk) {
        logits = st.feed(ch, true, 0)?;
    }
    let top = logits.as_ref().map(|l| model::argmax(l)).unwrap_or(0);
    Ok(String::from_utf8_lossy(tok.piece(top)).trim().to_lowercase().starts_with("yes"))
}

fn claims_done(text: &str) -> bool {
    let t = text.trim().to_lowercase();
    !t.ends_with('?') && ["done", "opened", "typed", "clicked", "pressed", "created", "started", "launched", "closed", "saved", "added", "moved", "searched", "navigated", "switched", "went to", "i've ", "i have ", "is open", "is now", "are now", "now open", "completed", "finished"].iter().any(|w| t.contains(w))
}
pub fn generate_agent(engine: Arc<Engine>, id: String, mut messages: Vec<ChatMessage>, params: GenParams, cancel: Arc<AtomicBool>, mut cfg: tools::AgentCfg, rx: std::sync::mpsc::Receiver<AgentMsg>) {
    let _perf = crate::os::perf_hold();
    let video_skill = !cfg.pc && (cfg.video || tools::made_video(&messages));
    let tools_json = if cfg.pc { tools::pc_schema() } else { tools::schema(video_skill) };
    let first_turn = !messages.iter().any(|m| m.role == "assistant");
    let seed = format!("{}{}", cfg.workspace.display(), messages.iter().find(|m| m.role == "user").map(|m| m.content.as_str()).unwrap_or(""));
    let _pc_guard = if cfg.pc { Some(PcGuard::start(&cancel)) } else { None };
    let small = engine.tok.lfm_tools;
    let do_it = if params.effort == Effort::Off && engine.tok.style != tokenizer::ChatStyle::Qwen4 { format!(" {}{}", tools::DIRECT, if small { tools::DO_IT } else { "" }) } else if small { tools::DO_IT.to_string() } else { String::new() };
    let base_n = if cfg.pc {
        if cfg.session.is_empty() {
            let s = PcSession::open("", &[]);
            let at = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
            if let Some(u) = messages.get_mut(at) {
                u.content = format!("{}\n{PC_TASK}{}", s.pending, u.content);
            }
            messages.insert(0, s.messages[0].clone());
        } else {
            let task = messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
            let s = PcSession::current(&cfg.session, &messages, &mut PC_SESSION.lock().unwrap_or_else(|e| e.into_inner()));
            messages = s.with(&format!("{PC_TASK}{task}"));
        }
        if first_turn {
            ipc::send(&Json::obj().set("type", "skill").set("id", &id).set("name", "pc").set("label", "PC Maxxer"));
        }
        1
    } else if video_skill {
        messages.insert(0, ChatMessage::new("system", tools::STATIC_PROMPT));
        messages.insert(1, ChatMessage::new("system", tools::VIDEO_SKILL));
        messages.insert(2, ChatMessage::new("system", &format!("{} {}{}", tools::system_prompt(&cfg), tools::video_look(&seed), do_it)));
        if first_turn {
            ipc::send(&Json::obj().set("type", "skill").set("id", &id).set("name", "video").set("label", "Video maker"));
        }
        2
    } else {
        messages.insert(0, ChatMessage::new("system", tools::STATIC_PROMPT));
        let style = if small { "" } else { tools::STYLE };
        messages.insert(1, ChatMessage::new("system", format!("{}{do_it} {style}", tools::system_prompt(&cfg)).trim_end()));
        1
    };
    let base_len = tokenizer::chat_prompt_full(&engine.tok, &messages[..base_n], params.effort, Some(&tools_json), false).map(|v| v.len()).unwrap_or(0);
    if params.name && !cfg.pc {
        name_chat(&engine, &id, &messages, params.effort, Some(&tools_json), base_len, stop_with(&cancel));
    }
    let mut always: std::collections::HashSet<String> = cfg.allow.iter().cloned().collect();
    let (mut total_n, mut secs, mut ttft) = (0usize, 0f64, None::<f64>);
    let (mut files, mut added, mut removed, mut actions) = (std::collections::HashSet::new(), 0usize, 0usize, 0usize);
    let mut last: Option<Turn> = None;
    let started = Instant::now();
    let (mut web_used, mut force_answer) = (0usize, params.summary);
    let question: String = messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.chars().take(400).collect()).unwrap_or_default();
    let (mut worked, mut trouble, mut nudged, mut nudged_now, mut checks) = (false, String::new(), false, false, 0usize);
    let mut repeat = (String::new(), 0usize);
    let mut seen: std::collections::HashMap<String, (String, usize)> = std::collections::HashMap::new();
    let mut whole: std::collections::HashMap<String, std::collections::HashSet<usize>> = std::collections::HashMap::new();
    let mut turned = 0usize;
    let mut shut_tools: Vec<String> = Vec::new();
    let mut seen_text: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut stuck = 0usize;
    let mut row = (String::new(), 0usize);
    let mut agreed = false;
    let mut query = String::new();
    let after_web = messages.iter().rposition(|m| m.role == "user").map(|u| messages[..u].iter().any(|m| m.tool_calls.iter().any(|c| tools::kind(&c.name) == "web"))).unwrap_or(false);
    let own = false;
    let hands = tools::handles(&question);
    let need = tools::lookups(&question, cfg.web_max);
    let mut nosurf = own && after_web && !tools::seeks(&question);
    force_answer = force_answer || nosurf && !hands;
    let (mut misses, mut found) = (0usize, 0usize);
    let room = (context_of(&engine) * 3 / 5).max(3000);
    let research_over = |used: usize| used >= cfg.web_max || started.elapsed().as_secs() >= cfg.web_secs;
    let step_think = if params.think_limit == 0 { 0 } else { (params.think_limit * 3 / 8).max(params.think_limit.min(1000)) };
    for step in 0..(if cfg.pc { 80 } else { 120 }) {
        if cfg.pc {
            compact_views(&mut messages);
        }
        let mut params = params.clone();
        params.no_tools = force_answer;
        params.tools = !force_answer;
        params.think_limit = step_think;
        params.place = Some(cfg.workspace.clone());
        params.early = step == 0 && !cfg.used && !force_answer;
        params.twice = messages.iter().rev().take(5).any(|m| m.role == "tool" && m.content.contains("are exactly the same, so nothing was changed"));
        params.refused = shut_tools.clone();
        if cfg.pc {
            params.temp = if step == 0 { 0.0 } else { 0.3 };
            params.copy_ahead = true;
            params.act_first = step == 0 || nudged_now;
            nudged_now = false;
        }
        let mut ids = match tokenizer::chat_prompt_with(&engine.tok, &messages, params.effort, Some(&tools_json)) {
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
        let mut turn = match run_turn(&engine, &id, &ids, &params, &cancel, base_len) {
            Ok(t) => t,
            Err(e) => {
                ipc::send(&Json::obj().set("type", "error").set("id", &id).set("message", e));
                return;
            }
        };
        total_n += turn.n;
        secs += turn.secs;
        ttft.get_or_insert(turn.ttft_ms);
        if small && actions == 0 && turn.calls.is_empty() && !turn.cancelled && !turn.full && !params.no_tools {
            turn.calls.extend(tools::file_in(&turn.text, &messages));
        }
        let mut cm = ChatMessage::new("assistant", turn.text.trim());
        cm.reasoning = turn.reasoning.trim().to_string();
        cm.tool_calls = turn.calls.clone();
        messages.push(cm);
        let said = turn.text.trim();
        let open = !cfg.pc && turn.calls.is_empty() && !turn.cancelled && !turn.full && !params.no_tools && !said.ends_with('?');
        let empty = open
            && if engine.tok.lfm_tools {
                !nudged && actions == 0 && only_said(said) && !(cfg.used && wonders(&question))
            } else {
                checks < 2 && (actions > 0 || cfg.used && said.len() < 1500) && (said.is_empty() || unfinished(&engine, &messages, params.effort, &tools_json).unwrap_or(false))
            };
        let retry = empty || cfg.pc && !nudged && turn.calls.is_empty() && !turn.cancelled && !turn.full && (!worked || !trouble.is_empty()) && claims_done(&turn.text);
        ipc::send(&Json::obj().set("type", "turn_end").set("id", &id).set("step", step).set("calls", turn.calls.len()).set("retry", retry).set("note", empty.then(|| RECHECK.to_string())));
        if retry && !cancel.load(Ordering::Relaxed) {
            nudged = true;
            nudged_now = true;
            if empty {
                checks += 1;
                messages.push(ChatMessage::new("user", RECHECK));
                last = Some(turn);
                continue;
            }
            let why = if trouble.is_empty() { "You have not used the computer tool for this task yet, so nothing happened on the computer.".to_string() } else { format!("The last action did not work: {trouble}") };
            messages.push(ChatMessage::new("user", format!("[Check] {why} Do it now with the computer tool. If it cannot be done, say that it did not work.")));
            last = Some(turn);
            continue;
        }
        let stop = turn.cancelled || turn.calls.is_empty() || turn.full || force_answer;
        if !stop {
            let (mut refused, mut ran) = (0usize, 0usize);
            cfg.room = room.min(context_of(&engine).saturating_sub(turn.prompt + turn.n) * 3 / 2).max(3000);
            let mut broke = false;
            for (k, call) in turn.calls.iter().enumerate() {
                let cid = format!("{id}.{step}.{k}");
                if broke {
                    messages.push(ChatMessage::new("tool", "Not done, because the step before it did not work."));
                    continue;
                }
                let more = cfg.pc && call.name == "computer" && turn.calls.get(k + 1).map(|c| c.name == "computer").unwrap_or(false);
                let unasked = cfg.pc && !agreed && tools::arg(call, "confirmed").is_some();
                let joined = if more || unasked {
                    let mut c = call.clone();
                    if unasked {
                        c.args.retain(|(k, _)| k != "confirmed");
                    }
                    if more {
                        c.args.push(("brief".into(), "true".into()));
                    }
                    Some(c)
                } else {
                    None
                };
                let call = joined.as_ref().unwrap_or(call);
                let asked = if cfg.pc && call.name == "computer" && tools::arg(call, "action").map(|a| a.trim().eq_ignore_ascii_case("ask")).unwrap_or(false) {
                    let q = tools::arg(call, "question").or(tools::arg(call, "text")).unwrap_or("Should I go on?").to_string();
                    Some(tokenizer::ToolCall { name: "ask".into(), args: vec![("question".into(), q)] })
                } else {
                    None
                };
                let call = asked.as_ref().unwrap_or(call);
                let cut = (small && tools::cuts(call, &question, &turn.text)).then(|| {
                    let mut c = call.clone();
                    c.args.iter_mut().filter(|a| a.0 == "new").for_each(|a| a.1.clear());
                    c
                });
                let call = cut.as_ref().unwrap_or(call);
                let web = tools::kind(&call.name) == "web";
                if web && nosurf && !research_over(web_used) {
                    refused += 1;
                    let o = skip_tool(&id, &cid, call, "Answered without searching", "This was not run: what you already have is enough. Answer the user now.");
                    messages.push(ChatMessage::new("tool", o.model));
                    continue;
                }
                if web && research_over(web_used) {
                    refused += 1;
                    let o = skip_tool(&id, &cid, call, "Research limit reached", if small { "The research limit is reached, so this was not run. Do not search or browse again. If the user also asked for a file or a change, do that now with what you have, the file tools still work. Then answer, and say briefly what you could not confirm." } else { "The research limit is reached, so this was not run. Do not search or browse again. Answer the user now with what you found, and say briefly what you could not confirm." });
                    messages.push(ChatMessage::new("tool", o.model));
                    continue;
                }
                if !cfg.pc && !web && call.name != "read" {
                    let this = outline(call);
                    row = if this == row.0 { (this, row.1 + 1) } else { (this, 1) };
                    if row.1 > ROW_STOP {
                        refused += 1;
                        let o = skip_tool(&id, &cid, call, "Stopped a repeated call", "This was not run: it is nearly the same call as the ones before it, and they brought nothing new. Tell the user in two or three plain sentences what is done and what is still open.");
                        messages.push(ChatMessage::new("tool", o.model));
                        continue;
                    }
                }
                if web {
                    if let Some(q) = tools::arg(call, "query").filter(|q| !q.trim().is_empty()) {
                        query = q.trim().chars().take(200).collect();
                    }
                }
                if small && matches!(call.name.as_str(), "ask" | "ask_user") && tools::arg(call, "question").map(tools::begs).unwrap_or(false) {
                    let o = tools::ToolOut::ok("Went on without asking".into(), "The app itself asks the user whenever a step needs approval, so there is no need to ask. Do the step now with the tool.".into(), String::new());
                    ipc::send(&Json::obj().set("type", "tool_call").set("id", &id).set("call", &cid).set("name", call.name.as_str()).set("kind", tools::kind(&call.name)).set("label", tools::label(&call.name)).set("args", args_json(call)));
                    ipc::send(&Json::obj().set("type", "tool_result").set("id", &id).set("call", &cid).set("ok", true).set("title", o.title.as_str()).set("detail", "").set("model", o.model.as_str()).set("ms", 0u64));
                    ran += 1;
                    actions += 1;
                    messages.push(ChatMessage::new("tool", o.model));
                    continue;
                }
                let focus = format!("{query} {question}");
                let mut o = run_tool(&id, &cid, room, call, &cfg, &mut always, &rx, &cancel, focus.trim());
                ran += 1;
                let told = o.model.clone();
                if cfg.pc && call.name == "ask" {
                    agreed = o.ok;
                }
                if cfg.pc && call.name == "computer" {
                    if o.ok {
                        let looked = matches!(tools::arg(call, "action").unwrap_or("look").trim().to_lowercase().as_str(), "look" | "wait" | "move");
                        worked = worked || !looked;
                        if !looked {
                            trouble.clear();
                        }
                    } else {
                        trouble = o.model.chars().take(300).collect();
                        broke = true;
                    }
                    let this = format!("{:?}", call.args);
                    repeat = if this == repeat.0 && (!o.ok || o.model.contains(crate::desktop::SAME)) { (this, repeat.1 + 1) } else { (this, 0) };
                    if repeat.1 > 0 {
                        o.model.push_str("\n[You did exactly this before and it changed nothing. Do something different, or tell the user it did not work.]");
                    }
                }
                if web && o.ok && small {
                    let same = seen.entry(format!("{}{:?}", call.name, call.args)).or_insert_with(|| (String::new(), 0));
                    if same.0 == o.model {
                        o.model = "[This is exactly what the same call brought before. Use other search words, open one of the results, or go on with what you already know and say what you could not confirm.]".into();
                    } else {
                        *same = (o.model.clone(), 1);
                    }
                }
                if web {
                    web_used += 1;
                    let over = research_over(web_used);
                    let empty = !o.ok || told.contains("does not appear on this page") || told.contains("Elements: (none)") && told.len() < 400 || o.model.starts_with("[This is exactly what the same call brought before");
                    if empty {
                        misses += 1;
                    } else {
                        found += 1;
                    }
                    let enough = own && (found >= need || found > 0 && misses >= 2 || misses >= 4);
                    if own && (over || enough) {
                        nosurf = true;
                        force_answer = force_answer || !hands;
                        o.model.push_str(if hands { "\n\n[That is enough from the web. Now do the rest of the request with it, then answer.]" } else { "\n\n[That is enough from the web. Answer the user now.]" });
                    } else if over {
                        o.model.push_str(if small { "\n\n[Research limit reached. Do not search or browse again. If the user also asked for a file or a change, do that now with what you found, then answer.]" } else { "\n\n[Research limit reached. Answer the user now with what you found. Do not search or browse again.]" });
                    } else {
                        o.model.push_str(&format!("\n\n[Web lookups used: {web_used} of {}. Answer as soon as you have enough.]", cfg.web_max));
                    }
                }
                if !cfg.pc && !web && call.name != "ask" && call.name != "ask_user" {
                    if small && call.name == "read" && o.ok {
                        let lines = o.model.split("\n[showing lines").next().unwrap_or("").to_string();
                        if let Some(p) = o.path.clone().filter(|_| !lines.trim().is_empty()) {
                            let from = tools::arg(call, "offset").and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1).max(1);
                            let span = from..from + lines.lines().count();
                            let known = whole.entry(p).or_default();
                            if span.clone().all(|i| known.contains(&i)) {
                                o.model = "[You already have these lines: they are part of the file you read above, and nothing has changed since. Do the next open step with it, or answer the user.]".into();
                            } else {
                                known.extend(span);
                            }
                        }
                    } else if !o.ok && matches!(call.name.as_str(), "edit" | "write") {
                        whole.clear();
                    }
                    let same = seen.entry(format!("{}{:?}", call.name, call.args)).or_insert_with(|| (String::new(), 0));
                    if same.0 == o.model || same.1 > 0 && o.model.starts_with("[You already have these lines") {
                        same.1 += 1;
                    } else {
                        *same = (o.model.clone(), 1);
                    }
                    let times = same.1;
                    if o.added + o.removed > 0 {
                        whole.clear();
                        seen_text.clear();
                        shut_tools.clear();
                    }
                    if o.ok && (o.added + o.removed > 0 || call.name == "video") {
                        stuck = 0;
                    } else if !o.ok {
                        stuck += 1;
                    }
                    if stuck >= STUCK_STOP || (!o.ok && times >= if small { SAME_SOON } else { SAME_STOP }) {
                        force_answer = true;
                        o.model.push_str("\n\n[Too many steps in a row did not work, so the tools are now off. Tell the user in two or three plain sentences what went wrong and what you would try next. Do not say it is done.]");
                    } else if stuck > 0 && stuck % STUCK_HINT == 0 && !o.ok {
                        o.model.push_str(&format!("\n\n[{stuck} steps in a row did not work. Stop repeating this. Read the first error again, look at the lines before the one it names, or write that whole part of the file again in a simpler way.]"));
                    } else if o.ok && tools::kind(&call.name) == "read" && times >= READ_STOP {
                        force_answer = true;
                        o.model = format!("[This is the same result for the {times}th time, so the tools are now off. Tell the user in two or three plain sentences what is done and what is still open.]");
                    } else if o.ok && tools::kind(&call.name) == "read" && times > 1 {
                        let note = "[You already have exactly this and nothing has changed since. Do the next open step with it, or answer the user.]";
                        o.model.push_str("\n\n");
                        o.model.push_str(note);
                    } else if times > 1 && !o.ok {
                        o.model.push_str("\n\n[You already did exactly this and got the same result. Doing it again will not help: change something else first.]");
                    }
                }
                if o.added + o.removed > 0 || call.name == "read" {
                    row = (String::new(), 0);
                } else if row.1 >= ROW_HINT {
                    o.model.push_str(&format!("\n\n[This was the {}th nearly identical call in a row. Use what you already have, or do the next step that is really open.]", row.1));
                }
                if o.model != told {
                    ipc::send(&Json::obj().set("type", "tool_model").set("id", &id).set("call", &cid).set("model", o.model.as_str()));
                }
                actions += 1;
                if let Some(p) = &o.path {
                    if o.added + o.removed > 0 {
                        files.insert(p.clone());
                    }
                }
                added += o.added;
                removed += o.removed;
                messages.push(ChatMessage::new("tool", o.model));
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
            }
            turned += (refused > 0 && ran == 0) as usize;
            if turned > if small { 1 } else { 0 } {
                force_answer = true;
            }
        }
        let cancelled = turn.cancelled || cancel.load(Ordering::Relaxed);
        last = Some(turn);
        if stop || cancelled {
            break;
        }
    }
    let Some(t) = last else { return };
    let share = parts(&engine.tok, &messages, Some(&tools_json), if messages.last().map(|m| m.role == "assistant").unwrap_or(false) { 0 } else { t.n });
    if cfg.pc && !cfg.session.is_empty() {
        let pending = if cancel.load(Ordering::Relaxed) { "[The user stopped the last task.]".to_string() } else { String::new() };
        *PC_SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(PcSession { key: cfg.session.clone(), messages, pending });
    }
    let mut stats = done_json(&t, total_n, secs, ttft.unwrap_or(0.0));
    stats.push("parts", share);
    stats.push("actions", actions);
    stats.push("files_changed", files.len());
    stats.push("lines_added", added);
    stats.push("lines_removed", removed);
    ipc::send(&Json::obj().set("type", "done").set("id", &id).set("cancelled", t.cancelled || cancel.load(Ordering::Relaxed)).set("stats", stats));
}


const WHOLE: usize = 120;
const READ_STOP: usize = 4;
const REDO: [&str; 11] = ["correct", "fixed", "fix ", "issue", "improved", "working version", "mistake", "error", "problem", "updated version", "better version"];
const DODGE: [&str; 22] = ["i don't have", "i do not have", "i can't", "i cannot", "i'm not able", "i am not able", "i'm unable", "i am unable", "i'm not sure", "i am not sure", "i'm sorry", "i am sorry", "i apologize", "i'm not aware", "i won't", "i should note", "i should be clear", "i need to clarify", "i need more", "sorry,", "unfortunately, i", "as an ai"];

struct Out<'a> {
    id: &'a str,
    tok: &'a tokenizer::Tokenizer,
    dec: StreamDecoder,
    pending: String,
    pending_n: usize,
    n: usize,
    thinking: bool,
    think_end: Option<u32>,
    think_start: Option<u32>,
    skip_line: bool,
    call_sent: usize,
    told: usize,
    harmony: Option<[u32; 4]>,
    hmode: u8,
    hchan: String,
    last_flush: Instant,
    raw: String,
    reasoning: String,
    think_n: usize,
    quiet: bool,
    tools: bool,
    mute: bool,
    spots: Vec<(usize, usize)>,
    said: Vec<u32>,
    call: Option<String>,
    calls: Vec<tokenizer::ToolCall>,
    tc: (Option<u32>, Option<u32>),
    lfm: bool,
    drafting: bool,
    client: Option<Vec<(String, Vec<String>)>>,
    blocks: Vec<(String, bool)>,
}

#[allow(dead_code)]
impl<'a> Out<'a> {
    fn new(id: &'a str, tok: &'a tokenizer::Tokenizer, params: &GenParams, ids: &[u32]) -> Out<'a> {
        let marks = tok.think_marks();
        Out {
            id,
            tok,
            dec: StreamDecoder::default(),
            pending: String::new(),
            pending_n: 0,
            n: 0,
            thinking: tok.opens_think(ids),
            think_end: marks.map(|m| m.1),
            think_start: marks.map(|m| m.0),
            skip_line: false,
            call_sent: 0,
            told: 0,
            harmony: if tok.style == tokenizer::ChatStyle::Harmony { ["<|channel|>", "<|message|>", "<|end|>", "<|start|>"].iter().map(|s| tok.special(s)).collect::<Option<Vec<u32>>>().map(|v| [v[0], v[1], v[2], v[3]]) } else { None },
            hmode: if ids.last().copied() == tok.special("<|message|>") { 0 } else { 1 },
            hchan: String::new(),
            last_flush: Instant::now(),
            raw: String::new(),
            reasoning: String::new(),
            think_n: 0,
            quiet: params.effort == Effort::Off,
            tools: params.tools,
            mute: false,
            spots: Vec::new(),
            said: Vec::new(),
            call: None,
            calls: Vec::new(),
            tc: if tok.lfm_tools { (tok.special("<|tool_call_start|>"), tok.special("<|tool_call_end|>")) } else { (tok.special("<tool_call>"), tok.special("</tool_call>")) },
            lfm: tok.lfm_tools,
            drafting: false,
            client: params.client_tools.as_deref().map(client_order),
            blocks: Vec::new(),
        }
    }

    fn again(&self) {
        if let Some(c) = self.call.as_deref().filter(|_| self.drafting) {
            ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "progress").set("chars", c.len()).set("delta", c).set("redo", true).set("count", 0usize));
        }
    }

    fn prep(&mut self, state: &str) {
        if self.mute {
            return;
        }
        ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", state).set("count", self.n - self.told));
        self.told = self.n;
        self.last_flush = Instant::now();
    }

    fn doubt(&self) -> Option<(usize, usize, bool)> {
        if !self.quiet || self.thinking || self.call.is_some() || self.raw.matches("```").count() % 2 == 1 {
            return None;
        }
        let mut from = self.raw.len().saturating_sub(400);
        while !self.raw.is_char_boundary(from) {
            from += 1;
        }
        if self.raw.contains("\n\n") && self.raw.rsplit("\n\n").next().map(crate::leash::regrets).unwrap_or(false) {
            return None;
        }
        let (at, own) = crate::leash::slip(&self.raw[from..], from == 0, self.tools)?;
        let i = self.spots.iter().rposition(|s| s.1 <= from + at)?;
        (i > 0).then(|| (self.spots[i].0, self.spots[i].1, own))
    }

    fn rounds(&self) -> Option<(usize, usize)> {
        if self.thinking || self.call.is_some() || !self.raw.ends_with(['.', '!', '?', '\n']) {
            return None;
        }
        let open = self.raw.match_indices("```").map(|m| m.0 + 3).collect::<Vec<_>>();
        if open.len() % 2 == 1 {
            return None;
        }
        let mut from = self.raw.len().saturating_sub(3000).max(open.last().copied().unwrap_or(0)).max(crate::leash::last_regret(&self.raw));
        while !self.raw.is_char_boundary(from) {
            from += 1;
        }
        if self.raw[from..].contains("</") {
            return None;
        }
        let at = from + crate::leash::rounds(&self.raw[from..])?;
        self.spots.iter().rfind(|s| s.1 <= at).copied().filter(|s| s.0 > 0)
    }

    fn closing(&self) -> Option<(usize, usize)> {
        let spot = self.rounds()?;
        let told = &self.raw[..spot.1];
        (told.ends_with("\n\n") && told.split_whitespace().count() >= WHOLE).then_some(spot)
    }

    fn copied(&self) -> Option<(usize, usize)> {
        if self.thinking || self.call.is_some() {
            return None;
        }
        let marks: Vec<usize> = self.raw.match_indices("```").map(|m| m.0).collect();
        let [a, b, c] = marks[..] else { return None };
        let body = |at: usize| self.raw[at + 3..].split_once('\n').map(|s| s.1.trim_start().to_lowercase());
        let (first, second) = (body(a)?, body(c)?);
        let lead: String = second.chars().take(15).collect();
        let between = self.raw[b + 3..c].to_lowercase();
        if lead.chars().count() < 15 || b - a < 400 || !first.starts_with(&lead) || !REDO.iter().any(|w| between.contains(w)) {
            return None;
        }
        self.spots.iter().rfind(|s| s.1 <= b + 3).copied()
    }

    fn retold(&self, least: usize) -> Option<(usize, usize)> {
        if self.thinking || self.call.is_some() || !self.raw.ends_with(['.', '!', '?', '\n']) || self.raw.contains("```") || self.raw.contains("</") {
            return None;
        }
        let at = crate::leash::retold(&self.raw, least.max(crate::leash::last_regret(&self.raw)))?;
        self.spots.iter().rfind(|s| s.1 <= at).copied()
    }

    fn lead(&self) -> Option<u32> {
        self.said.iter().copied().find(|t| Some(*t) != self.think_start && Some(*t) != self.think_end && !self.tok.decode(&[*t]).trim().is_empty())
    }

    fn line_start(&self, spot: (usize, usize), given: usize) -> (usize, usize) {
        let line = self.raw[..spot.1].rfind('\n').map(|p| p + 1).unwrap_or(0);
        self.spots.iter().rev().find(|s| s.1 <= line).copied().filter(|s| s.0 > given && spot.1 - s.1 < 300).unwrap_or(spot)
    }

    fn boasts(&self) -> bool {
        if !self.quiet || self.n > 24 || self.call.is_some() || self.thinking {
            return false;
        }
        let s = self.raw.trim_start().to_lowercase().replace('’', "'");
        let thing = ["the file", "the page", "the script", "the game", "the app", "the program", "the project", "it"].iter().any(|t| s.strip_prefix(t).map(|r| [" is written", " is saved", " is ready", " is created", " is done", " is finished", " has been ", " was written", " was created", "'s written", "'s ready", "'s done"].iter().any(|w| r.starts_with(w))).unwrap_or(false));
        thing || ["i've written", "i've created", "i've saved", "i've built", "i've made", "i have written", "i have created", "i have saved", "i have built", "i have made"].iter().any(|p| s.starts_with(p))
    }

    fn dodges(&self) -> bool {
        if !self.quiet || self.n > 24 || self.call.is_some() || self.thinking {
            return false;
        }
        let s = self.raw.trim_start().to_lowercase().replace('’', "'");
        DODGE.iter().any(|p| s.starts_with(p))
    }

    fn notes(&self) -> bool {
        self.quiet && self.n <= 240 && self.call.is_none() && !self.thinking && crate::leash::notes(&self.raw)
    }

    fn strays(&self, plain: bool) -> bool {
        if self.n > 72 || self.call.is_some() || self.thinking {
            return false;
        }
        let s = self.raw.trim_start().to_lowercase().replace('’', "'");
        if plain && ["<tool_call", "<|tool_call", "<function="].iter().any(|p| s.starts_with(p)) {
            return true;
        }
        if !self.quiet {
            return false;
        }
        if ["let me break this down", "let me think", "let me consider", "let me recall", "first, i should", "first, i need", "i should clarify", "i need to figure"].iter().any(|p| s.contains(p)) {
            return true;
        }
        let s = s.lines().next().unwrap_or("").trim_start_matches(['*', '#', ' ', '1', '.']);
        ["the user is ", "the user wants", "the user ask", "the user's ", "the user just", "the user has", "the user need", "the user would", "this user ", "用户"].iter().any(|p| s.contains(p)) || ["thinking process", "okay, i need to", "okay, let me", "okay, so i", "we need to answer", "we are asked", "let me think", "analyze the request"].iter().any(|p| s.starts_with(p))
    }

    fn hush(&mut self) -> bool {
        let on = self.quiet && self.thinking;
        if on {
            self.pending.clear();
            self.pending_n = 0;
        }
        on
    }

    fn was_thinking(&mut self) {
        let text = std::mem::take(&mut self.raw);
        self.pending.clear();
        self.pending_n = 0;
        if text.trim().is_empty() {
            return;
        }
        redo(self.id);
        if !self.quiet {
            self.reasoning.push_str(&text);
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", text).set("count", 0usize).set("think", true).set("think_done", true));
        }
        self.last_flush = Instant::now();
    }

    fn think_over(&mut self) {
        if self.hush() {
            self.thinking = false;
            return;
        }
        ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
        self.pending_n = 0;
        self.thinking = false;
        self.last_flush = Instant::now();
    }

    fn open_block(&mut self, start: &str) {
        if self.client.is_some() {
            self.blocks.push((start.to_string(), false));
        }
    }

    fn client_calls(&self) -> Option<(Vec<tokenizer::ToolCall>, bool)> {
        let order = self.client.as_ref()?;
        let mut calls = Vec::new();
        for (text, shut) in &self.blocks {
            let got = if !shut { None } else if self.lfm { strict_lfm(text, order) } else { strict_calls(text) };
            let cut = got.is_none();
            calls.extend(got.unwrap_or_default());
            if cut {
                return Some((calls, true));
            }
        }
        Some((calls, false))
    }

    fn end(&mut self) -> Option<(Vec<tokenizer::ToolCall>, bool)> {
        let client = self.client_calls();
        if let Some(buf) = self.call.take() {
            if self.lfm {
                self.calls.extend(parse_lfm_calls(&buf));
            } else if let Some(c) = parse_call(&buf) {
                self.calls.push(c);
            }
        }
        client
    }

    fn finish(&mut self) {
        self.flush();
        if !self.pending.is_empty() {
            self.pending_n = 1;
            self.flush();
        }
    }

    fn push(&mut self, t: u32) {
        self.n += 1;
        crate::telemetry::token(self.thinking);
        self.said.push(t);
        if self.tc.0.is_some() && Some(t) == self.tc.0 {
            self.flush();
            self.call = Some(String::new());
            self.open_block("");
            self.call_sent = 0;
            self.told = self.n;
            self.last_flush = Instant::now();
            ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "start").set("count", 1usize));
            return;
        }
        if let Some(buf) = self.call.as_mut() {
            if Some(t) == self.tc.1 {
                let s = std::mem::take(buf);
                self.call = None;
                if let Some(b) = self.blocks.last_mut() {
                    b.1 = true;
                }
                if self.lfm {
                    self.calls.extend(parse_lfm_calls(&s));
                } else if let Some(c) = parse_call(&s) {
                    self.calls.push(c);
                }
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "end").set("count", self.n - self.told));
                return;
            }
            let piece = self.dec.push(self.tok, t);
            buf.push_str(&piece);
            if let Some(b) = self.blocks.last_mut() {
                b.0.push_str(&piece);
            }
            if self.last_flush.elapsed().as_millis() >= 50 {
                let name = if self.lfm {
                    let b = buf.trim_start().trim_start_matches('[').trim_start();
                    b.find('(').map(|e| b[..e].trim().to_string()).filter(|n| !n.is_empty())
                } else {
                    buf.find("<function=").and_then(|i| buf[i + 10..].find('>').map(|e| buf[i + 10..i + 10 + e].to_string()))
                };
                let mut from = self.call_sent.min(buf.len());
                while !buf.is_char_boundary(from) {
                    from -= 1;
                }
                let delta = buf[from..].to_string();
                self.call_sent = buf.len();
                self.last_flush = Instant::now();
                ipc::send(&Json::obj().set("type", "tool_prep").set("id", self.id).set("state", "progress").set("chars", buf.len()).set("name", name).set("delta", delta).set("count", self.n - self.told));
                self.told = self.n;
            }
            return;
        }
        if let Some([chan, msg, end, start]) = self.harmony {
            if t == chan {
                self.hmode = 2;
                self.hchan.clear();
                return;
            }
            if t == msg {
                self.hmode = 0;
                let analysis = self.hchan.trim().starts_with("analysis");
                if analysis != self.thinking {
                    self.flush();
                }
                self.thinking = analysis;
                return;
            }
            if t == end {
                if self.hush() {
                    self.thinking = false;
                } else if self.thinking {
                    ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n + 1).set("think", true).set("think_done", true));
                    self.pending_n = 0;
                    self.thinking = false;
                    self.last_flush = Instant::now();
                } else {
                    self.flush();
                }
                self.hmode = 1;
                return;
            }
            if t == start {
                self.hmode = 1;
                return;
            }
            if self.hmode == 2 {
                let piece = self.dec.push(self.tok, t);
                self.hchan.push_str(&piece);
                return;
            }
            if self.hmode == 1 {
                let _ = self.dec.push(self.tok, t);
                return;
            }
        }
        if !self.thinking && Some(t) == self.think_start && self.think_end.is_some() && self.raw.trim().is_empty() {
            self.thinking = true;
            self.skip_line = self.tok.style == tokenizer::ChatStyle::Gemma;
            return;
        }
        if self.skip_line {
            let piece = self.dec.push(self.tok, t);
            if piece.contains('\n') {
                self.skip_line = false;
            }
            return;
        }
        if self.thinking && Some(t) == self.think_end {
            self.think_over();
            return;
        }
        if !self.thinking && Some(t) == self.think_end && self.think_end.is_some() && !self.raw.contains("think>") && !self.raw.contains('`') {
            self.was_thinking();
            return;
        }
        let piece = self.dec.push(self.tok, t);
        if self.thinking {
            self.reasoning.push_str(&piece);
            self.think_n += 1;
        } else {
            self.spots.push((self.said.len() - 1, self.raw.len()));
            self.raw.push_str(&piece);
        }
        self.pending.push_str(&piece);
        self.pending_n += 1;
        if self.last_flush.elapsed().as_millis() >= 16 || self.n == 1 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.mute {
            self.pending.clear();
            self.pending_n = 0;
        }
        if self.pending_n > 0 && !self.hush() {
            ipc::send(&Json::obj().set("type", "tokens").set("id", self.id).set("text", std::mem::take(&mut self.pending)).set("count", self.pending_n).set("think", self.thinking));
            self.pending_n = 0;
            self.last_flush = Instant::now();
        }
    }
}
pub fn parse_messages(msg: &Json) -> Vec<ChatMessage> {
    if let Some(arr) = msg.get("messages").and_then(|m| m.as_arr()) {
        let out: Vec<ChatMessage> = arr
            .iter()
            .filter_map(|m| {
                let role = m.str_of("role")?;
                if !matches!(role, "user" | "assistant" | "system" | "tool") {
                    return None;
                }
                let mut cm = ChatMessage::new(role, m.str_of("content").unwrap_or(""));
                cm.reasoning = m.str_of("reasoning").unwrap_or("").to_string();
                if let Some(calls) = m.get("tool_calls").and_then(|c| c.as_arr()) {
                    for c in calls {
                        let Some(name) = c.str_of("name") else { continue };
                        let mut args = Vec::new();
                        if let Some(Json::Obj(kv)) = c.get("args") {
                            for (k, v) in kv {
                                let s = match v {
                                    Json::Str(s) => s.clone(),
                                    other => other.to_string(),
                                };
                                args.push((k.clone(), s));
                            }
                        }
                        cm.tool_calls.push(tokenizer::ToolCall { name: name.to_string(), args });
                    }
                }
                Some(cm)
            })
            .collect();
        if !out.is_empty() {
            return out;
        }
    }
    vec![ChatMessage::new("user", msg.str_of("prompt").unwrap_or(""))]
}

fn json_arg(v: &Json) -> Option<String> {
    match v {
        Json::Null => None,
        Json::Str(s) => Some(s.clone()),
        Json::Bool(b) => Some(b.to_string()),
        Json::Num(n) if n.fract() == 0.0 && n.abs() < 1e15 => Some(format!("{}", *n as i64)),
        other => Some(other.to_string()),
    }
}

fn json_calls(j: &Json, out: &mut Vec<tokenizer::ToolCall>) {
    match j {
        Json::Arr(items) => items.iter().for_each(|i| json_calls(i, out)),
        Json::Obj(_) => {
            let f = j.get("function").filter(|f| matches!(f, Json::Obj(_))).unwrap_or(j);
            let Some(name) = f.str_of("name") else { return };
            let mut args = Vec::new();
            let a = f.get("arguments").or_else(|| f.get("parameters")).or_else(|| f.get("args"));
            let parsed = match a {
                Some(Json::Str(s)) => crate::json::parse(s).ok(),
                Some(other) => Some(other.clone()),
                None => None,
            };
            if let Some(Json::Obj(kv)) = parsed {
                for (k, v) in kv {
                    if let Some(s) = json_arg(&v) {
                        args.push((k, s));
                    }
                }
            }
            out.push(tokenizer::ToolCall { name: name.to_string(), args });
        }
        _ => {}
    }
}

struct Py<'a> {
    b: &'a [u8],
    i: usize,
}

impl Py<'_> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.i += 1;
        }
    }
    fn ident(&mut self) -> String {
        let s = self.i;
        while matches!(self.peek(), Some(c) if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'-') {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.b[s..self.i]).into_owned()
    }
    fn string(&mut self) -> Option<String> {
        let q = self.peek()?;
        let triple = self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..]);
        self.i += if triple { 3 } else { 1 };
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = self.peek()?;
            if c == q && (!triple || self.b.get(self.i..self.i + 3) == Some(&[q, q, q][..])) {
                self.i += if triple { 3 } else { 1 };
                return Some(String::from_utf8_lossy(&out).into_owned());
            }
            if c == b'\\' {
                self.i += 1;
                let e = self.peek()?;
                self.i += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'0' => out.push(0),
                    b'\\' | b'\'' | b'"' => out.push(e),
                    b'\n' => {}
                    b'u' | b'x' => {
                        let n = if e == b'u' { 4 } else { 2 };
                        let hex = self.b.get(self.i..self.i + n).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok());
                        match hex.and_then(char::from_u32) {
                            Some(ch) => {
                                self.i += n;
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            None => out.extend_from_slice(&[b'\\', e]),
                        }
                    }
                    other => out.extend_from_slice(&[b'\\', other]),
                }
                continue;
            }
            out.push(c);
            self.i += 1;
        }
    }
    fn bracket(&mut self) -> Option<String> {
        let s = self.i;
        let mut depth = 0i32;
        while let Some(c) = self.peek() {
            match c {
                b'\'' | b'"' => {
                    self.string()?;
                    continue;
                }
                b'[' | b'{' | b'(' => depth += 1,
                b']' | b'}' | b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i += 1;
                        break;
                    }
                }
                _ => {}
            }
            self.i += 1;
        }
        let raw = String::from_utf8_lossy(&self.b[s..self.i]).into_owned();
        let fixed = raw.replace('\'', "\"").replace("True", "true").replace("False", "false").replace("None", "null");
        Some(crate::json::parse(&fixed).map(|j| j.to_string()).unwrap_or(raw))
    }
    fn value(&mut self) -> Option<Option<String>> {
        let c = self.peek()?;
        if c == b'\'' || c == b'"' {
            return self.string().map(Some);
        }
        if matches!(c, b'r' | b'R' | b'f' | b'F' | b'b' | b'B') && matches!(self.b.get(self.i + 1), Some(b'\'' | b'"')) {
            self.i += 1;
            return self.string().map(Some);
        }
        if c == b'[' || c == b'{' {
            return self.bracket().map(Some);
        }
        let s = self.i;
        while matches!(self.peek(), Some(c) if !matches!(c, b',' | b')' | b']')) {
            self.i += 1;
        }
        let w = String::from_utf8_lossy(&self.b[s..self.i]).trim().to_string();
        Some(match w.as_str() {
            "None" | "null" => None,
            "True" | "true" => Some("true".into()),
            "False" | "false" => Some("false".into()),
            _ => Some(w),
        })
    }
}

pub fn parse_lfm_calls(s: &str) -> Vec<tokenizer::ToolCall> {
    let t = s.trim();
    let mut out = Vec::new();
    let body = t.trim_start_matches('[').trim_start();
    if body.starts_with('{') {
        if let Ok(j) = crate::json::parse(t) {
            json_calls(&j, &mut out);
            return out;
        }
    }
    let mut p = Py { b: t.as_bytes(), i: 0 };
    p.ws();
    if p.peek() == Some(b'[') {
        p.i += 1;
    }
    loop {
        p.ws();
        match p.peek() {
            None | Some(b']') => break,
            Some(b',') => {
                p.i += 1;
                continue;
            }
            _ => {}
        }
        let name = p.ident();
        p.ws();
        if name.is_empty() || p.peek() != Some(b'(') {
            break;
        }
        p.i += 1;
        let mut args: Vec<(String, String)> = Vec::new();
        let mut pos = 0usize;
        let mut closed = false;
        loop {
            p.ws();
            match p.peek() {
                None => break,
                Some(b')') => {
                    p.i += 1;
                    closed = true;
                    break;
                }
                Some(b',') => {
                    p.i += 1;
                    continue;
                }
                _ => {}
            }
            let save = p.i;
            let key = p.ident();
            p.ws();
            let key = if !key.is_empty() && p.peek() == Some(b'=') {
                p.i += 1;
                p.ws();
                key
            } else {
                p.i = save;
                let k = tools::positional(&name, pos).unwrap_or("value").to_string();
                pos += 1;
                k
            };
            let before = p.i;
            match p.value() {
                Some(Some(v)) => args.push((key, v)),
                Some(None) => {}
                None => break,
            }
            if p.i == before {
                p.i += 1;
            }
        }
        out.push(tokenizer::ToolCall { name, args });
        if !closed {
            break;
        }
    }
    out
}

fn loose_args(body: &str) -> Vec<(String, String)> {
    let known = |k: &str| !k.is_empty() && k.len() <= 24 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if let Some(Json::Obj(o)) = body.find('{').and_then(|a| body.rfind('}').filter(|b| *b > a).and_then(|b| crate::json::parse(&body[a..=b]).ok())) {
        let v: Vec<(String, String)> = o.iter().filter(|(k, _)| known(k)).map(|(k, v)| (k.to_string(), v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))).collect();
        if !v.is_empty() {
            return v;
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    let mut rest = body;
    while let Some(a) = rest.find('<') {
        let r = &rest[a + 1..];
        let Some(e) = r.find('>') else { break };
        let tag = &r[..e];
        let after = &r[e + 1..];
        let named = tag.find("name=").map(|p| tag[p + 5..].trim_start_matches(['"', '\'']).split(['"', '\'', ' ', '>']).next().unwrap_or("")).or_else(|| tag.split_once('=').map(|x| x.1.trim_matches(['"', '\'', ' '])));
        let bare = tag.trim();
        let key = named.unwrap_or(bare);
        let end = if named.is_some() { ["</parameter", "<parameter "].iter().filter_map(|m| after.find(m)).min().or_else(|| after.rfind("</")) } else { after.find(&format!("</{bare}>")) };
        match end.filter(|_| !tag.starts_with('/') && known(key) && !tag.contains("invoke") && !tag.contains("function")) {
            Some(end) => {
                out.push((key.to_string(), after[..end].to_string()));
                rest = &after[end..];
            }
            None => rest = after,
        }
    }
    out
}

pub fn parse_call(s: &str) -> Option<tokenizer::ToolCall> {
    let f = s.find("<function=")?;
    let rest = &s[f + 10..];
    let e = rest.find('>')?;
    let name = rest[..e].trim().to_string();
    let mut body = &rest[e + 1..];
    let mut args = Vec::new();
    while let Some(p) = body.find("<parameter=") {
        let r = &body[p + 11..];
        let Some(e) = r.find('>') else { break };
        let key = r[..e].trim().to_string();
        let r2 = &r[e + 1..];
        let end = r2.find("</parameter>").or_else(|| r2.find("<parameter=")).or_else(|| r2.find("</function>")).unwrap_or(r2.len());
        let mut v = &r2[..end];
        if let Some(x) = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')) {
            v = x;
        }
        if let Some(x) = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')) {
            v = x;
        }
        args.push((key, v.to_string()));
        body = &r2[end..];
    }
    if args.is_empty() {
        args = loose_args(rest[e + 1..].split("</function>").next().unwrap_or(""));
    }
    (!name.is_empty()).then_some(tokenizer::ToolCall { name, args })
}

fn client_order(tools: &str) -> Vec<(String, Vec<String>)> {
    tools
        .lines()
        .filter_map(|l| crate::json::parse(l).ok())
        .filter_map(|j| {
            let f = j.get("function")?;
            let keys = match f.get("parameters").and_then(|p| p.get("properties")) {
                Some(Json::Obj(props)) => props.iter().map(|p| p.0.clone()).collect(),
                _ => Vec::new(),
            };
            Some((f.str_of("name")?.to_string(), keys))
        })
        .collect()
}

fn strict_calls(s: &str) -> Option<Vec<tokenizer::ToolCall>> {
    let mut out = Vec::new();
    let mut s = s.trim_start();
    while !s.is_empty() {
        let (name, mut body) = s.strip_prefix("<function=")?.split_once('>')?;
        let mut args: Vec<(String, String)> = Vec::new();
        loop {
            body = body.trim_start();
            if let Some(r) = body.strip_prefix("</function>") {
                s = r.trim_start();
                break;
            }
            let (key, r) = body.strip_prefix("<parameter=")?.split_once('>')?;
            let (at, after) = r.match_indices("</parameter>").map(|m| (m.0, &r[m.0 + m.1.len()..])).find(|m| (!r.starts_with(['\r', '\n']) || r[..m.0].ends_with('\n')) && ["<parameter=", "</function>"].iter().any(|t| m.1.trim_start().starts_with(t)))?;
            let v = &r[..at];
            let v = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')).unwrap_or(v);
            let v = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')).unwrap_or(v);
            let key = key.trim();
            if key.is_empty() || args.iter().any(|a| a.0 == key) {
                return None;
            }
            args.push((key.to_string(), v.to_string()));
            body = after;
        }
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        out.push(tokenizer::ToolCall { name: name.to_string(), args });
    }
    (!out.is_empty()).then_some(out)
}

#[derive(Clone)]
enum Lit {
    Str(String),
    Word(String),
    List(Vec<Lit>),
    Dict(Vec<(String, Lit)>),
}

impl Lit {
    fn json(&self) -> String {
        match self {
            Lit::Str(s) => Json::from(s).to_string(),
            Lit::Word(w) => w.clone(),
            Lit::List(v) => format!("[{}]", v.iter().map(Lit::json).collect::<Vec<_>>().join(", ")),
            Lit::Dict(v) => format!("{{{}}}", v.iter().map(|(k, v)| format!("{}: {}", Json::from(k), v.json())).collect::<Vec<_>>().join(", ")),
        }
    }

    fn get(&self, key: &str) -> Option<&Lit> {
        match self {
            Lit::Dict(v) => v.iter().find(|x| x.0 == key).map(|x| &x.1),
            _ => None,
        }
    }
}

fn plain_number(s: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let s = s.strip_prefix('-').unwrap_or(s);
    let (s, e) = s.split_once(['e', 'E']).map(|(s, e)| (s, Some(e))).unwrap_or((s, None));
    let (s, f) = s.split_once('.').map(|(s, f)| (s, Some(f))).unwrap_or((s, None));
    digits(s) && (s == "0" || !s.starts_with('0')) && f.map(digits).unwrap_or(true) && e.map(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e))).unwrap_or(true)
}

struct Strict<'a> {
    p: Py<'a>,
    json: bool,
}

impl Strict<'_> {
    fn eat(&mut self, c: u8) -> bool {
        self.p.ws();
        let hit = self.p.peek() == Some(c);
        self.p.i += hit as usize;
        hit
    }

    fn next(&mut self, end: u8) -> Option<()> {
        (self.eat(b',') || self.p.peek() == Some(end)).then_some(())
    }

    fn hex(&self, at: usize, n: usize) -> Option<u32> {
        let h = self.p.b.get(at..at + n).filter(|h| h.iter().all(u8::is_ascii_hexdigit))?;
        u32::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok()
    }

    fn escape(&mut self, out: &mut Vec<u8>) -> Option<()> {
        let e = self.p.peek()?;
        self.p.i += 1;
        match e {
            b'n' => out.push(b'\n'),
            b't' => out.push(b'\t'),
            b'r' => out.push(b'\r'),
            b'\\' | b'\'' | b'"' => out.push(e),
            b'\n' => {}
            b'/' if self.json => out.push(b'/'),
            b'b' if self.json => out.push(8),
            b'f' if self.json => out.push(12),
            b'0' => {
                let mut v = 0;
                for _ in 0..2 {
                    let Some(d) = self.p.peek().filter(|d| (b'0'..=b'7').contains(d)) else { break };
                    v = v * 8 + d - b'0';
                    self.p.i += 1;
                }
                out.push(v);
            }
            b'x' | b'u' | b'U' => {
                let n = match e {
                    b'x' => 2,
                    b'u' => 4,
                    _ => 8,
                };
                let i = self.p.i;
                let hi = self.hex(i, n);
                let lo = hi.filter(|h| n == 4 && (0xD800..0xDC00).contains(h) && self.p.b[i + 4..].starts_with(b"\\u")).and_then(|_| self.hex(i + 6, 4)).filter(|l| (0xDC00..0xE000).contains(l));
                let (code, n) = match (hi, lo) {
                    (Some(h), Some(l)) => (Some(0x10000 + ((h - 0xD800) << 10) + (l - 0xDC00)), 10),
                    _ => (hi, n),
                };
                match code.and_then(char::from_u32) {
                    Some(c) => {
                        self.p.i += n;
                        out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                    None => out.extend_from_slice(&[b'\\', e]),
                }
            }
            _ => out.extend_from_slice(&[b'\\', e]),
        }
        Some(())
    }

    fn string(&mut self) -> Option<String> {
        let raw = matches!(self.p.peek()?, b'r' | b'R');
        self.p.i += raw as usize;
        let q = [self.p.peek().filter(|c| matches!(c, b'\'' | b'"'))?; 3];
        let q = if self.p.b[self.p.i..].starts_with(&q) { &q[..] } else { &q[..1] };
        self.p.i += q.len();
        let mut out = Vec::new();
        loop {
            let c = self.p.peek()?;
            if self.p.b[self.p.i..].starts_with(q) {
                self.p.i += q.len();
                return String::from_utf8(out).ok();
            }
            self.p.i += 1;
            if c != b'\\' {
                out.push(c);
            } else if raw {
                out.extend([c, self.p.peek()?]);
                self.p.i += 1;
            } else {
                self.escape(&mut out)?;
            }
        }
    }

    fn value(&mut self, depth: usize) -> Option<Lit> {
        if depth > 60 {
            return None;
        }
        self.p.ws();
        let c = self.p.peek()?;
        if matches!(c, b'\'' | b'"') || matches!(c, b'r' | b'R') && matches!(self.p.b.get(self.p.i + 1), Some(b'\'' | b'"')) {
            return self.string().map(Lit::Str);
        }
        if self.eat(b'[') {
            let mut list = Vec::new();
            while !self.eat(b']') {
                list.push(self.value(depth + 1)?);
                self.next(b']')?;
            }
            return Some(Lit::List(list));
        }
        if self.eat(b'{') {
            let mut dict: Vec<(String, Lit)> = Vec::new();
            while !self.eat(b'}') {
                self.p.ws();
                let key = self.string()?;
                if !self.eat(b':') || dict.iter().any(|d| d.0 == key) {
                    return None;
                }
                dict.push((key, self.value(depth + 1)?));
                self.next(b'}')?;
            }
            return Some(Lit::Dict(dict));
        }
        let from = self.p.i;
        while matches!(self.p.peek(), Some(c) if c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.' | b'_')) {
            self.p.i += 1;
        }
        let word = std::str::from_utf8(&self.p.b[from..self.p.i]).ok()?;
        Some(Lit::Word(match word {
            "True" | "true" => "true".to_string(),
            "False" | "false" => "false".to_string(),
            "None" | "null" => "null".to_string(),
            n if plain_number(n) => n.to_string(),
            _ => return None,
        }))
    }

    fn call(&mut self, order: &[(String, Vec<String>)]) -> Option<tokenizer::ToolCall> {
        self.p.ws();
        let name = self.p.ident();
        if name.is_empty() || !self.eat(b'(') {
            return None;
        }
        let keys = order.iter().find(|t| t.0 == name).map(|t| &t.1[..]).unwrap_or(&[]);
        let mut args: Vec<(String, Lit)> = Vec::new();
        let mut named = false;
        while !self.eat(b')') {
            let save = self.p.i;
            let mut key = self.p.ident();
            if !key.is_empty() && self.eat(b'=') {
                named = true;
            } else {
                self.p.i = save;
                key = keys.get(args.len()).filter(|_| !named)?.clone();
            }
            if args.iter().any(|a| a.0 == key) {
                return None;
            }
            args.push((key, self.value(0)?));
            self.next(b')')?;
        }
        Some(tokenizer::ToolCall { name, args: lit_args(args) })
    }
}

fn lit_args(args: Vec<(String, Lit)>) -> Vec<(String, String)> {
    args.into_iter()
        .filter_map(|(k, v)| match v {
            Lit::Str(s) => Some((k, s)),
            Lit::Word(w) if w == "null" => None,
            v => Some((k, v.json())),
        })
        .collect()
}

fn lit_call(v: &Lit) -> Option<tokenizer::ToolCall> {
    let f = v.get("function").filter(|f| matches!(f, Lit::Dict(_))).unwrap_or(v);
    let Some(Lit::Str(name)) = f.get("name").filter(|n| !matches!(n, Lit::Str(s) if s.is_empty())) else { return None };
    let own;
    let args = match f.get("arguments").or_else(|| f.get("parameters")).or_else(|| f.get("args")) {
        Some(Lit::Str(s)) => {
            own = strict_json(s)?;
            Some(&own)
        }
        a => a,
    };
    let args = match args {
        Some(Lit::Dict(d)) => d.clone(),
        Some(_) => return None,
        None => Vec::new(),
    };
    Some(tokenizer::ToolCall { name: name.clone(), args: lit_args(args) })
}

fn strict_json(s: &str) -> Option<Lit> {
    let mut p = Strict { p: Py { b: s.as_bytes(), i: 0 }, json: true };
    let v = p.value(0)?;
    p.p.ws();
    p.p.peek().is_none().then_some(v)
}

fn strict_lfm(s: &str, order: &[(String, Vec<String>)]) -> Option<Vec<tokenizer::ToolCall>> {
    let s = s.trim();
    if s.strip_prefix('[').unwrap_or(s).trim_start().starts_with('{') {
        return match strict_json(s)? {
            Lit::List(v) => v.iter().map(lit_call).collect(),
            v => Some(vec![lit_call(&v)?]),
        };
    }
    let mut p = Strict { p: Py { b: s.as_bytes(), i: 0 }, json: false };
    let listed = p.eat(b'[');
    let mut out = vec![p.call(order)?];
    while p.eat(b',') {
        p.p.ws();
        if p.p.peek().map(|c| c == b']').unwrap_or(true) {
            break;
        }
        out.push(p.call(order)?);
    }
    let shut = !listed || p.eat(b']');
    (shut && p.p.i == s.len()).then_some(out)
}

#[cfg(test)]
pub mod client_tests {
    use super::*;
    use crate::tokenizer::{fake, ChatStyle};

    pub const TOOLS: &str = "{\"type\": \"function\", \"function\": {\"name\": \"write\", \"parameters\": {\"type\": \"object\", \"properties\": {\"filePath\": {\"type\": \"string\"}, \"content\": {\"type\": \"string\"}}, \"required\": [\"filePath\", \"content\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"todoread\"}}\n{\"type\": \"function\", \"function\": {\"name\": \"save\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"content\": {\"type\": \"string\"}}, \"required\": [\"path\", \"content\"]}}}\n";
    const QWEN: (ChatStyle, bool) = (ChatStyle::Qwen4, false);
    const LFM: (ChatStyle, bool) = (ChatStyle::QwenPlain, true);

    fn ids(tok: &tokenizer::Tokenizer, text: &str) -> Vec<u32> {
        let marks = ["<tool_call>", "</tool_call>", "<|tool_call_start|>", "<|tool_call_end|>"];
        let mut out = Vec::new();
        let mut rest = text;
        while let Some((at, m, id)) = marks.iter().filter_map(|m| Some((rest.find(m)?, m, tok.special(m)?))).min() {
            out.extend(tok.encode(&rest[..at]));
            out.push(id);
            rest = &rest[at + m.len()..];
        }
        out.extend(tok.encode(rest));
        out
    }

    fn params(tools: &str) -> GenParams {
        let mut p = GenParams::for_effort(Effort::Off, 100);
        p.no_tools = true;
        p.plain = true;
        p.client_tools = Some(tools.into());
        client_params(&mut p);
        p
    }

    pub fn done_of((style, lfm): (ChatStyle, bool), tools: &str, text: &str) -> Json {
        let tok = fake(style, lfm);
        let mut out = Out::new("x", &tok, &params(tools), &[]);
        ids(&tok, text).into_iter().for_each(|t| out.push(t));
        out.finish();
        let (calls, cut) = out.end().unwrap();
        client_done(Json::obj().set("type", "done").set("stats", Json::obj().set("tokens", 5usize)), &out.raw, &calls, cut)
    }

    fn shown(calls: &[tokenizer::ToolCall]) -> String {
        calls.iter().map(|c| format!("{}({})", c.name, c.args.iter().map(|a| format!("{}={:?}", a.0, a.1)).collect::<Vec<_>>().join(", "))).collect::<Vec<_>>().join(" ")
    }

    fn got(family: (ChatStyle, bool), text: &str) -> (String, bool) {
        let j = done_of(family, TOOLS, text);
        let calls = j.get("calls").and_then(|c| c.as_arr()).unwrap().iter().map(|c| {
            let args = c.get("args").and_then(|a| a.as_arr()).unwrap().iter().map(|a| match a.as_arr() {
                Some([Json::Str(k), Json::Str(v)]) => (k.clone(), v.clone()),
                _ => panic!("{c}"),
            }).collect();
            tokenizer::ToolCall { name: c.str_of("name").unwrap().to_string(), args }
        }).collect::<Vec<_>>();
        (shown(&calls), j.bool_of("cut").unwrap())
    }

    fn check(family: (ChatStyle, bool), text: &str, calls: &str, cut: bool) {
        assert_eq!(got(family, text), (calls.to_string(), cut), "{text}");
    }

    fn qwen(body: &str) -> String {
        format!("<tool_call>\n{body}\n</tool_call>")
    }

    fn write(content: &str) -> String {
        format!("<function=write>\n<parameter=filePath>\na\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>")
    }

    fn lfm(body: &str) -> String {
        format!("<|tool_call_start|>{body}<|tool_call_end|>")
    }

    const NASTY: [&str; 11] = ["", "f(\"</parameter><parameter=x>\");\nb", "f(\"</parameter></function>\");\nb", "\n", "\n  x\r\ny\n\n", "it's \"here\", and more", "a\\nb \\d+ \\\\ \\", "s.push_str(\"</parameter>\\n\");\nlet b = 2;", "x </function> y", "</parameter> </parameter>", "[('True', None)], b=1)]"];

    #[test]
    fn client_values_survive_unchanged() {
        for v in NASTY {
            let want = format!("write(filePath=\"a\", content={v:?})");
            check(QWEN, &qwen(&write(v)), &want, false);
            let call = tokenizer::ToolCall { name: "write".into(), args: vec![("filePath".into(), "a".into()), ("content".into(), v.into())] };
            check(LFM, &lfm(&tokenizer::lfm_call_text(&[call])), &want, false);
        }
    }

    #[test]
    fn client_calls_of_qwen() {
        let todo = "<function=todoread>\n</function>";
        check(QWEN, "Hi", "", false);
        check(QWEN, &format!("Hi\n{}\n{}", qwen(todo), qwen(&write("x"))), "todoread() write(filePath=\"a\", content=\"x\")", false);
        check(QWEN, &qwen(&format!("{}\n{todo}", write("x"))), "write(filePath=\"a\", content=\"x\") todoread()", false);
        for bad in ["<function=write>\n<parameter=content>\nhalf a fi", "{\"name\": \"write\", \"arguments\": {}}", "", "write a file", "<function=>\n</function>", "<function=write>\n<parameter=content>\nx\n</parameter>", &write("x\n</parameter>\n</function>\ny"), "<function=write>\nx\n</function>", "<function=write>\n<parameter=content>\na\n</parameter>\n<parameter=content>\nb\n</parameter>\n</function>"] {
            check(QWEN, &qwen(bad), "", true);
            check(QWEN, &format!("{}{}{}", qwen(todo), qwen(bad), qwen(todo)), "todoread()", true);
        }
        for open in ["<tool_call>", "<tool_call>\n<function=write>\n<parameter=content>\nha", &format!("<tool_call>\n{todo}\n")] {
            check(QWEN, &format!("{}{open}", qwen(todo)), "todoread()", true);
        }
        check(QWEN, &format!("<tool_call>\n{}", qwen(todo)), "", true);
    }

    #[test]
    fn client_calls_of_lfm() {
        check(LFM, &lfm("[write('a', 'b'), todoread(), write(content='x', filePath=\"\"\"y\"\"\",)]"), "write(filePath=\"a\", content=\"b\") todoread() write(content=\"x\", filePath=\"y\")", false);
        check(LFM, &lfm("write('a', content='b')"), "write(filePath=\"a\", content=\"b\")", false);
        check(LFM, &lfm("[f(a=['True story', 'None of it', 'it\\'s done', None, True], b={'n': 9007199254740993, 'x': [1.50, -2e+5,]}, c=12345678901234567890, d=None, e=False)]"), "f(a=\"[\\\"True story\\\", \\\"None of it\\\", \\\"it's done\\\", null, true]\", b=\"{\\\"n\\\": 9007199254740993, \\\"x\\\": [1.50, -2e+5]}\", c=\"12345678901234567890\", e=\"false\")", false);
        check(LFM, &lfm("[f(a='\\x41\\u00e9\\ud83d\\ude00\\033[1m\\d\\u+041', b=r'\\bfoo\\n')]"), &format!("f(a={:?}, b={:?})", "Aé😀\u{1b}[1m\\d\\u+041", "\\bfoo\\n"), false);
        for json in ["{\"name\": \"write\", \"arguments\": {\"filePath\": \"a\\/b\", \"n\": 9007199254740993, \"z\": null}}", "[{\"type\": \"function\", \"function\": {\"name\": \"write\", \"arguments\": \"{\\\"filePath\\\": \\\"a/b\\\", \\\"n\\\": 9007199254740993}\"}}]"] {
            check(LFM, &lfm(json), "write(filePath=\"a/b\", n=\"9007199254740993\")", false);
        }
        for bad in ["[write(filePath='a.txt', content='it's here, and more')]", "[write(filePath='a.txt', content='half a fi", "[write(filePath='a.txt'", "[write(filePath='a.txt')", "write filePath a", "", "[]", "[write(filePath='a', 'b')]", "[write('a', filePath='b')]", "[write('a', 'b', 'c')]", "[todoread('a')]", "[nope('a')]", "[write(filePath='a' 'b')]", "[write(filePath='a'), b')]", "[write(filePath='a')] x", "[write(filePath=a b)]", "[write(filePath='a',, content='b')]", "[write(content=[1, 2)]", "[write(content={'a': 1, 'a': 2})]", "{\"name\": \"write\", \"arguments\": {\"a\": 1}", "{\"arguments\": {}}", "{\"name\": \"write\", \"arguments\": [1]}"] {
            check(LFM, &lfm(bad), "", true);
            check(LFM, &format!("{}{}{}", lfm("[todoread()]"), lfm(bad), lfm("[todoread()]")), "todoread()", true);
        }
        check(LFM, "<|tool_call_start|>[todoread()]", "", true);
        assert!(strict_lfm(&format!("[f(a={})]", "[".repeat(100_000)), &[]).is_none());
    }

    #[test]
    fn client_params_turn_tools_on() {
        let p = params(TOOLS);
        assert!(p.tools && !p.no_tools && !p.plain);
        let mut p = GenParams::for_effort(Effort::Off, 100);
        p.no_tools = true;
        assert!(client_params(&mut p).is_none() && p.no_tools && !p.tools);
    }

    #[test]
    fn client_free_turns_keep_the_lenient_calls() {
        for ((style, lfm), text, calls) in [(QWEN, "<tool_call>\n<function=write>\n<parameter=content>\nhalf a fi", "write(content=\"half a fi\")"), (LFM, "<|tool_call_start|>[read('a.txt', 5), shell('ls'), write(content='x', path='b", "read(path=\"a.txt\", offset=\"5\") shell(command=\"ls\") write(content=\"x\")")] {
            let tok = fake(style, lfm);
            let mut out = Out::new("x", &tok, &GenParams::for_effort(Effort::Off, 100), &[]);
            ids(&tok, text).into_iter().for_each(|t| out.push(t));
            assert!(out.end().is_none() && out.blocks.is_empty());
            assert_eq!(shown(&out.calls), calls);
        }
    }
}

#[cfg(test)]
mod spec_tests {
    use super::*;

    /// The copy scan must not walk the whole prompt when a window is set, but a
    /// repeat close enough to the tail still has to be found.
    #[test]
    fn seen_before_stays_inside_the_window() {
        let mut near: Vec<u32> = vec![1, 2, 3, 4];
        near.extend(std::iter::repeat(0u32).take(100));
        near.extend([1, 2, 3, 4]);
        assert_eq!(seen_before_win(&near, 6, 8192), vec![0, 0, 0, 0, 0, 0]);

        let mut far: Vec<u32> = vec![1, 2, 3, 4];
        far.extend(std::iter::repeat(0u32).take(9000));
        far.extend([1, 2, 3, 4]);
        assert!(seen_before_win(&far, 6, 8192).is_empty(), "an old repeat is out of the window");
        assert_eq!(seen_before_win(&far, 6, 0), vec![0, 0, 0, 0, 0, 0], "window 0 scans the whole history");
        assert!(seen_before_win(&[], 4, 8192).is_empty());
    }

    /// Both speculative paths draw from the model restricted to `bans`, which is
    /// what the plain path does: a banned token can never come out of either.
    #[test]
    fn bans_hold_in_the_speculative_paths() {
        let mut lg: Vec<f32> = (0..64).map(|i| -(i as f32) * 0.1).collect();
        lg[3] = 10.0; // the best token, but banned
        let bans = [3u32];
        let p = dist_but(&lg, &bans, 1.0, 8, 1.0);
        assert!(p.iter().all(|&(t, _)| t != 3), "{p:?}");
        let sum: f32 = p.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-4, "{sum}");
        assert_eq!(p[0].0, 0, "the best allowed token still leads: {p:?}");

        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..200 {
            assert_ne!(draw_but(&lg, &bans, 1.0, 8, 1.0, &mut rng), 3);
        }
        // Without bans the plain draw is used, byte for byte.
        let (mut a, mut b) = (42u64, 42u64);
        for _ in 0..200 {
            assert_eq!(draw_but(&lg, &[], 1.0, 8, 1.0, &mut a), model::sample(&lg, 1.0, 8, 1.0, &mut b));
        }
        assert_eq!(dist_but(&lg, &[], 1.0, 8, 1.0), model::sample_dist(&lg, 1.0, 8, 1.0));
        // An out-of-range ban is ignored, exactly as the plain path ignores it.
        assert_eq!(dist_but(&lg, &[9999u32], 1.0, 8, 1.0), model::sample_dist(&lg, 1.0, 8, 1.0));
    }

    /// Greedy argmax acceptance must equal the old verify+argmax loop for every
    /// prefix length, including k=0 and the final token from row `k`.
    #[test]
    fn greedy_accept_matches_argmax_verify() {
        let logits_of = |toks: &[u32]| -> Vec<f32> {
            toks.iter().flat_map(|&t| {
                let mut row = vec![-1.0f32; 32];
                row[t as usize] = 5.0;
                row
            }).collect()
        };
        let old = |lg: &[f32], d: &[u32], k: usize| -> (usize, u32) {
            let mut acc = 0;
            let next = loop {
                let row = &lg[acc * 32..(acc + 1) * 32];
                if acc == k {
                    break draw_but(row, &[], 0.0, 0, 1.0, &mut 42);
                }
                let t = draw_but(row, &[], 0.0, 0, 1.0, &mut 42);
                if t == d[acc] {
                    acc += 1;
                    continue;
                }
                break t;
            };
            (acc, next)
        };
        for (t, d, k) in [
            (vec![7, 8, 9, 11], vec![7, 8, 9], 3), // full match, next from row k
            (vec![7, 12, 9, 11], vec![7, 8, 9], 3), // partial match
            (vec![3, 8, 9, 11], vec![7, 8, 9], 3), // mismatch at 0
            (vec![4, 5], vec![4], 1), // full match, k=1
            (vec![5], vec![], 0), // k=0: only the anchor row
        ] {
            let lg = logits_of(&t);
            assert_eq!(greedy_accept(&t, &d, k), old(&lg, &d, k), "t={t:?} d={d:?} k={k}");
        }
        // dmax.comp breaks ties toward the smallest index, as does model::argmax.
        let mut tie = vec![-1.0f32; 32];
        tie[3] = 2.0;
        tie[9] = 2.0;
        assert_eq!(model::argmax(&tie), 3);
        assert_eq!(draw_but(&tie, &[], 0.0, 0, 1.0, &mut 42), 3);
    }

    /// `Fit::many` picks the full 4-row verify when the selector's chances are
    /// calibrated high, and falls back to k=1 when acceptance is low. It must
    /// never exceed the number of candidates.
    #[test]
    fn fit_many_scales_k_with_calibrated_confidence() {
        let mut fit = Fit::new();
        // Calibrate bins near 0.95 and 0.05 with 400 samples each.
        for _ in 0..400 {
            fit.learn(&[0.95, 0.95, 0.95, 0.95], 4, 4);
            fit.learn(&[0.05, 0.05, 0.05, 0.05], 4, 0);
        }
        for _ in 0..40 {
            fit.time(5, 0.0006);
        }
        let hi = vec![0.95f32; 4];
        let lo = vec![0.05f32; 4];
        assert_eq!(fit.many(&hi, 4, 0.00215), 4, "high confidence should use all 4 candidates");
        assert_eq!(fit.many(&lo, 4, 0.00215), 1, "low confidence should verify only 1 token");
        assert_eq!(fit.many(&hi, 2, 0.00215), 2, "k is capped by the candidate count");
        assert_eq!(fit.conf_k(&hi, 4, 0.8), 4, "high-confidence chain passes a strict conf cap");
        assert_eq!(fit.conf_k(&lo, 4, 0.8), 1, "conf_k always keeps at least 1 token");
    }

    /// The cheap pre-gate only skips after the real gate has measured a low
    /// chance, probes periodically, and resets once confidence recovers.
    #[test]
    fn fit_pre_gate_skips_then_probes() {
        let mut fit = Fit::new();
        assert!(!fit.pre_gate(0.0, 2), "disabled with gate=0");
        assert!(!fit.pre_gate(0.7, 0), "disabled with LMX_DPRE=0");
        fit.prev_chance = 0.2;
        assert!(fit.pre_gate(0.7, 2));
        assert!(fit.pre_gate(0.7, 2));
        assert!(!fit.pre_gate(0.7, 2), "third call must probe the real drafter");
        fit.prev_chance = 0.9;
        assert!(!fit.pre_gate(0.7, 2), "recovered confidence resets skipping");
        assert!(!fit.pre_gate(0.7, 2));
    }

    /// Greedy MTP verify with no bans accepts the same prefix and next token
    /// whether it reads GPU argmax rows (`greedy_accept`) or scans full logits
    /// with the old `draw_but` loop, even with top_k/top_p set (ignored at temp 0).
    #[test]
    fn mtp_greedy_fast_path_matches_logits_scan() {
        let vocab = 64usize;
        let rows = |toks: &[u32]| -> Vec<f32> {
            toks.iter().flat_map(|&t| {
                let mut row: Vec<f32> = (0..vocab).map(|i| ((i * 37 + t as usize * 11) % 23) as f32 * -0.25).collect();
                row[t as usize] = 9.5;
                row
            }).collect()
        };
        let old = |lg: &[f32], d: &[u32], k: usize, rng: &mut u64| -> (usize, u32) {
            let mut acc = 0usize;
            let next = loop {
                let row = &lg[acc * vocab..(acc + 1) * vocab];
                let t = draw_but(row, &[], 0.0, 40, 0.95, rng);
                if acc < k && t == d[acc] {
                    acc += 1;
                    continue;
                }
                break t;
            };
            (acc, next)
        };
        let cases = [
            (vec![5, 17, 42, 3], vec![5, 17, 42], 3), // full match, next from last row
            (vec![5, 17, 9, 3], vec![5, 17, 42], 3),  // mismatch at 2
            (vec![9, 17, 42, 3], vec![5, 17, 42], 3), // mismatch at 0
            (vec![8, 4], vec![8], 1),                 // k=1 full match
        ];
        for (t, d, k) in cases {
            let lg = rows(&t);
            let mut rng = 7u64;
            assert_eq!(greedy_accept(&t, &d, k), old(&lg, &d, k, &mut rng), "t={t:?} d={d:?} k={k}");
        }
    }

    #[test]
    fn argmax_but_respects_bans_and_empty_candidates() {
        let lg = [-2.0f32, 0.5, 0.5, 3.0];
        assert_eq!(argmax_but(&lg, &[]), Some(3));
        assert_eq!(argmax_but(&lg, &[3]), Some(1), "ties prefer the lowest index");
        assert_eq!(argmax_but(&lg, &[1, 2, 3]), Some(0));
        assert_eq!(argmax_but(&lg, &[0, 1, 2, 3]), None);
        assert_eq!(argmax_but(&[f32::NEG_INFINITY; 4], &[]), None);
    }
}
