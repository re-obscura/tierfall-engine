use super::*;

pub(crate) struct Fit {
    pub(super) seen: [f32; 12],
    pub(super) right: [f32; 12],
    pub(super) n: f32,
    pub(super) t: f32,
    pub(super) nn: f32,
    pub(super) nt: f32,
    pub(super) steps: f32,
    /// Consecutive confidence-gate refusals; every 64th of them runs anyway so
    /// the low bin keeps being measured instead of frozen.
    pub(super) skip: u32,
    /// Calibrated acceptance chance of the last position measured by the gate;
    /// used by the optional cheap pre-gate before paying for `draft_cands`.
    pub(super) prev_chance: f32,
    /// Consecutive pre-gate skips since the last drafter measurement.
    pub(super) pre_skip: u32,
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
    pub(super) fn pre_gate(&mut self, gate: f32, max_skip: u32) -> bool {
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

    pub(super) fn chance(&self, p: f32) -> f32 {
        let b = ((p * 12.0) as usize).min(11);
        self.right[b] / self.seen[b]
    }

    pub(super) fn learn(&mut self, sure: &[f32], tried: usize, acc: usize) {
        for (i, p) in sure.iter().enumerate().take(tried.min(acc + 1)) {
            let b = ((p * 12.0) as usize).min(11);
            self.seen[b] = self.seen[b] * 0.99 + 1.0;
            self.right[b] = self.right[b] * 0.99 + if i < acc { 1.0 } else { 0.0 };
        }
    }

    pub(super) fn time(&mut self, n: usize, dt: f32) {
        self.steps += 1.0;
        let a = (1.0 / self.steps).max(0.05);
        let (dn, dd) = (n as f32 - self.n, dt - self.t);
        self.n += a * dn;
        self.t += a * dd;
        self.nn = (1.0 - a) * (self.nn + a * dn * dn);
        self.nt = (1.0 - a) * (self.nt + a * dn * dd);
    }

    pub(super) fn cost(&self, n: usize) -> f32 {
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

    pub(super) fn many(&self, sure: &[f32], most: usize, spent: f32) -> usize {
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

pub(super) fn env_dconf() -> Option<f32> {
    pub(super) static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_DCONF").ok().and_then(|v| v.parse::<f32>().ok()).filter(|x| x.is_finite() && *x > 0.0))
}

pub(super) fn env_dmax() -> Option<usize> {
    pub(super) static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_DMAX").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v.clamp(1, 7)))
}

/// Number of cheap pre-gate spec skips after a gate refusal (0 = off).
pub(super) fn env_dpre() -> u32 {
    pub(super) static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| envi("LMX_DPRE", 0, 64) as u32)
}

/// Count gate-skip attempts in the speculative rate used by cooldown (0 = off).
pub(super) fn env_dgrate() -> bool {
    pub(super) static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LMX_DGRATE").ok().map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")).unwrap_or(false))
}

/// Native MTP speculative decoding in the API path (env-gated, default off).
pub(super) fn mtp_api_on() -> bool {
    pub(super) static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("LMX_MTP_API").ok().as_deref() {
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"),
        None => false,
    })
}

/// Greedy verify can read argmax tokens from the GPU instead of copying full
/// logits. Default on; "0"/"false"/"off" restores the old verify+sample path.
pub(super) fn env_verify_argmax() -> bool {
    crate::config::verify_argmax()
}

/// Native MTP phase timing (env-gated `LMX_MTP_STATS=1`, default off).
pub(super) fn mtp_stats_on() -> bool {
    pub(super) static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::config::env_bool("LMX_MTP_STATS", false))
}

/// Accumulated nanoseconds/counts for `spec_mtp_once`, read as a per-request
/// delta at the end of `turn_once` so no logging runs in the hot loop.
pub(super) struct MtpStats {
    pub(super) draft_ns: AtomicU64,
    pub(super) draft_calls: AtomicU64,
    pub(super) verify_ns: AtomicU64,
    pub(super) rollback_ns: AtomicU64,
    pub(super) restore_ns: AtomicU64,
    pub(super) catchup_ns: AtomicU64,
    pub(super) save_ns: AtomicU64,
    pub(super) maintain_ns: AtomicU64,
    pub(super) verifies: AtomicU64,
    pub(super) offered: AtomicU64,
    pub(super) accepted: AtomicU64,
}

impl MtpStats {
    pub(super) const fn new() -> Self {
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

    pub(super) fn snapshot(&self) -> [u64; 11] {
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

pub(super) static MTP_STATS: MtpStats = MtpStats::new();

pub(super) fn mtp_stats_add(cell: &AtomicU64, t: Instant) {
    cell.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

pub(super) fn envf(name: &str, dflt: f32, lo: f32, hi: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(dflt).clamp(lo, hi)
}

pub(super) fn envi(name: &str, dflt: usize, hi: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(dflt).min(hi)
}

pub struct GpuState {
    pub(super) fit: Fit,
    pub(super) pool: crate::ngpool::NgramPool,
    pub model: GpuModel,
    pub(super) live: Option<(GSession, Vec<u32>)>,
    pub(super) snap: Option<(GSession, Vec<u32>)>,
    pub(super) base: Option<(GSession, Vec<u32>)>,
    pub(super) trail: Option<(GSession, Vec<u32>)>,
    pub(super) stop: Option<Arc<AtomicBool>>,
    pub(super) mtp_broken: bool,
}

pub(super) const TRAIL: usize = 32;
pub(super) const STOPPED: &str = "stopped";

impl GpuState {
    pub(super) fn tread(&mut self) {
        let Some((s, c)) = &self.live else { return };
        let from = self.trail.as_ref().or(self.snap.as_ref()).map(|t| t.1.len()).unwrap_or(0);
        if c.len() >= from + TRAIL && self.model.leave_trail() {
            self.trail = Some((s.clone(), c.clone()));
        }
    }

    pub(super) fn stopped(&self) -> bool {
        self.stop.as_ref().map(|s| s.load(Ordering::Relaxed)).unwrap_or(false)
    }

    pub(super) fn sync_pool(&mut self) {
        if !self.pool.enabled() || self.pool.w() <= 0.0 {
            return;
        }
        self.pool.reset();
        if let Some((_, c)) = &self.live {
            self.pool.observe_many(c);
        }
    }

    pub(super) fn prepare(&mut self, ids: &[u32]) -> Result<usize, String> {
        let r = self.prepare_raw(ids)?;
        self.sync_pool();
        Ok(r)
    }

    pub(super) fn prepare_raw(&mut self, ids: &[u32]) -> Result<usize, String> {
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

    pub(super) fn keep(&mut self, from: usize, ids: &[u32]) {
        let ok = |t: &[u32]| t.len() <= from || ids.starts_with(t);
        if self.snap.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.snap = None;
        }
        if self.base.as_ref().map(|(_, t)| !ok(t)).unwrap_or(false) {
            self.base = None;
        }
    }

    pub(super) fn has_base(&self, prefix: &[u32]) -> bool {
        self.base.as_ref().map(|(_, c)| c.as_slice() == prefix).unwrap_or(false)
    }

    pub(super) fn mark_base(&mut self) -> Result<(), String> {
        self.model.snapshot_base()?;
        self.base = self.live.clone();
        Ok(())
    }

    pub(super) fn again(&mut self) -> Result<(), String> {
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

    pub(super) fn feed(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
        match self.feed_once(toks, want, swaps) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.feed_once(toks, want, swaps)
            }
            r => r,
        }
    }

    pub(super) fn spec(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64, bans: &[u32], gate: f32) -> Result<Option<(Vec<u32>, u32)>, String> {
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

    pub(super) fn feed_once(&mut self, toks: &[u32], want: bool, swaps: usize) -> Result<Option<Vec<f32>>, String> {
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

    pub(super) fn spec_once(&mut self, anchor: u32, k: usize, params: &GenParams, rng: &mut u64, bans: &[u32], gate: f32) -> Result<Option<(Vec<u32>, u32)>, String> {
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
            if let Err(e) = self.model.rollback_to(s, &before, &toks, acc) {
                self.live = None;
                return Err(e);
            }
        }
        c.extend_from_slice(&toks[..=acc]);
        if let Err(e) = self.model.maintain_n(acc + 1, 3) {
            self.live = None;
            return Err(e);
        }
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
    pub(super) fn spec_mtp(&mut self, anchor: u32, k: usize, params: &GenParams, stops: &[u32], bans: &[u32], rng: &mut u64) -> Result<Option<(Vec<u32>, u32)>, String> {
        match self.spec_mtp_once(anchor, k, params, stops, bans, rng) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.spec_mtp_once(anchor, k, params, stops, bans, rng)
            }
            r => r,
        }
    }

    pub(super) fn spec_mtp_once(&mut self, anchor: u32, k: usize, params: &GenParams, stops: &[u32], bans: &[u32], rng: &mut u64) -> Result<Option<(Vec<u32>, u32)>, String> {
        let (s, c) = self.live.as_mut().ok_or("no active session")?;
        let nmax = crate::config::mtp_n();
        let reach = k.min(nmax).min(self.model.ck_cap);
        if reach == 0 {
            return Ok(None);
        }
        let q = s.pos;
        let mut drafts: Vec<u32> = Vec::with_capacity(reach);
        let mut qdists: Vec<Vec<(u32, f32)>> = Vec::new();
        let stats = mtp_stats_on();
        let greedy = params.temp <= 0.0;
        let fast = greedy && bans.is_empty() && env_verify_argmax();
        if !greedy {
            qdists.reserve(reach);
        }
        let mut tok = anchor;
        let mut draft_steps = 0u64;
        let td = stats.then(Instant::now);
        for i in 0..reach {
            draft_steps += 1;
            let d = if fast {
                let r = if i == 0 { self.model.mtp_draft_prev_argmax(tok, q) } else { self.model.mtp_draft_chain_argmax(tok, q + i) };
                match r {
                    Ok(d) => d,
                    Err(e) => {
                        ipc::log("error", format!("MTP draft failed: {e}"));
                        self.mtp_broken = true;
                        return Ok(None);
                    }
                }
            } else {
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
                if greedy {
                    match argmax_but(&lg, bans) { Some(d) => d, None => break }
                } else {
                    let qd = dist_but(&lg, bans, params.temp, params.top_k, params.top_p);
                    if qd.is_empty() {
                        break;
                    }
                    let d = model::draw(&qd, rng);
                    qdists.push(qd);
                    d
                }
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

    pub(super) fn check(&mut self, anchor: u32, guess: &[u32], params: &GenParams, rng: &mut u64, bans: &[u32]) -> Result<(Vec<u32>, u32), String> {
        match self.check_once(anchor, guess, params, rng, bans) {
            Err(e) if e == crate::gmodel::LATE => {
                self.again()?;
                self.check_once(anchor, guess, params, rng, bans)
            }
            r => r,
        }
    }

    pub(super) fn check_once(&mut self, anchor: u32, guess: &[u32], params: &GenParams, rng: &mut u64, bans: &[u32]) -> Result<(Vec<u32>, u32), String> {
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

    pub(super) fn mark(&mut self) -> Result<(), String> {
        self.snap = None;
        self.model.snapshot()?;
        self.snap = self.live.clone();
        Ok(())
    }
}

