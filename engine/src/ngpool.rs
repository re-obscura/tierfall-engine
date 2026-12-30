#![allow(dead_code)]
// N-gram pool utilities.
// Prompt-ngram pool: an independent, lossless draft source for spec decoding.
//
// The pool keeps its own copy of the confirmed token sequence and a fixed-size
// hash table of 3/4-grams. It never touches the Turbo drafter; spec decoding in
// runtime.rs mixes its candidates with the Turbo proposal using rejection
// sampling whose proposal density is the exact mixture q_mix.

use std::sync::OnceLock;

use crate::model;

pub const HEADS: usize = 1 << 18;
pub const NODES: usize = 1 << 18;
pub const MAX_CHAIN: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub pos: u32,
    pub next: u32,
    pub check: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub enabled: bool,
    pub w: f32,
    pub key: usize,
    pub n_match: usize,
    pub max: usize,
    pub min_sure: f32,
    pub guard: f32,
    pub stats: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config { enabled: false, w: 0.4, key: 4, n_match: 12, max: 4, min_sure: 0.30, guard: 0.35, stats: false }
    }
}

fn flag(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| flag(&v)).unwrap_or(false)
}

fn env_num<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<T>().ok())
}

impl Config {
    fn from_env() -> Config {
        let mut c = Config::default();
        c.enabled = env_flag("LMX_NGRAM");
        if let Some(v) = env_num::<f32>("LMX_NGRAM_W") {
            if v.is_finite() {
                c.w = v.clamp(0.0, 0.8);
            }
        }
        if let Some(v) = env_num::<usize>("LMX_NGRAM_KEY") {
            if v == 3 || v == 4 {
                c.key = v;
            }
        }
        if let Some(v) = env_num::<usize>("LMX_NGRAM_MATCH") {
            c.n_match = v.clamp(4, 24);
        }
        if let Some(v) = env_num::<usize>("LMX_NGRAM_MAX") {
            c.max = v.clamp(1, 7);
        }
        if let Some(v) = env_num::<f32>("LMX_NGRAM_MIN_SURE") {
            if v.is_finite() {
                c.min_sure = v.clamp(0.0, 1.0);
            }
        }
        if let Some(v) = env_num::<f32>("LMX_NGRAM_GUARD") {
            if v.is_finite() {
                c.guard = v.clamp(0.0, 1.0);
            }
        }
        c.stats = std::env::var("LMX_NGRAM_STATS").map(|v| v.is_empty() || flag(&v)).unwrap_or(false);
        c
    }
}

fn hash_key(key: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (key.len() as u64);
    for &t in key {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h = h.rotate_left(17);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

fn bucket_of(h: u64) -> usize {
    ((h ^ (h >> 29)) as usize) & (HEADS - 1)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PoolStats {
    pub len: usize,
    pub used: u64,
    pub acc: u64,
    pub ema: f32,
    pub off_left: u32,
    pub nodes: usize,
    pub filled: usize,
}

pub struct NgramPool {
    cfg: Config,
    seq: Vec<u32>,
    heads: Vec<u32>,
    nodes: Vec<Node>,
    node_pos: usize,
    filled: usize,
    thin_toggle: bool,
    inserts: u64,
    stops: Vec<u32>,
    last_match: Vec<u32>,
    used: u64,
    acc: u64,
    ema: f32,
    ema_init: bool,
    before_guard: u32,
    off_left: u32,
}

static ENV: OnceLock<Config> = OnceLock::new();

impl NgramPool {
    pub fn from_env() -> NgramPool {
        NgramPool::with_config(*ENV.get_or_init(Config::from_env))
    }

    pub fn with_config(cfg: Config) -> NgramPool {
        NgramPool {
            cfg,
            seq: Vec::new(),
            heads: vec![0u32; HEADS],
            nodes: Vec::new(),
            node_pos: 0,
            filled: 0,
            thin_toggle: false,
            inserts: 0,
            stops: Vec::new(),
            last_match: Vec::new(),
            used: 0,
            acc: 0,
            ema: 1.0,
            ema_init: false,
            before_guard: 0,
            off_left: 0,
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.enabled
    }

    pub fn w(&self) -> f32 {
        self.cfg.w
    }

    pub fn min_sure(&self) -> f32 {
        self.cfg.min_sure
    }

    pub fn n_match(&self) -> usize {
        self.cfg.n_match
    }

    pub fn max(&self) -> usize {
        self.cfg.max
    }

    pub fn stats_enabled(&self) -> bool {
        self.cfg.stats
    }

    pub fn len(&self) -> usize {
        self.seq.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }

    pub fn set_stops(&mut self, stops: &[u32]) {
        self.stops.clear();
        self.stops.extend_from_slice(stops);
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            len: self.seq.len(),
            used: self.used,
            acc: self.acc,
            ema: if self.ema_init { self.ema } else { 1.0 },
            off_left: self.off_left,
            nodes: self.nodes.len(),
            filled: self.filled,
        }
    }

    /// Clear the sequence and hash table. Stops are kept so a mid-turn replay
    /// (LATE / restore) does not lose the stop set.
    pub fn reset(&mut self) {
        self.seq.clear();
        self.heads.iter_mut().for_each(|h| *h = 0);
        self.nodes.clear();
        self.node_pos = 0;
        self.filled = 0;
        self.thin_toggle = false;
        self.inserts = 0;
        self.last_match.clear();
        self.used = 0;
        self.acc = 0;
        self.ema = 1.0;
        self.ema_init = false;
        self.before_guard = 0;
        self.off_left = 0;
    }

    pub fn observe(&mut self, tok: u32) {
        self.seq.push(tok);
        let len = self.seq.len();
        let key_len = self.cfg.key;
        if key_len == 0 || len <= key_len {
            return;
        }
        let pos = len - 1;
        if pos > u32::MAX as usize {
            return;
        }
        // Occupancy guard: once >60% of buckets are occupied, insert only
        // every other token to slow bucket saturation.
        if self.filled * 5 > HEADS * 3 {
            self.thin_toggle = !self.thin_toggle;
            if self.thin_toggle {
                return;
            }
        }
        let h = hash_key(&self.seq[pos - key_len..pos]);
        let b = bucket_of(h);
        let old_head = self.heads[b];
        let (idx, next) = if self.nodes.len() < NODES {
            let idx = self.nodes.len();
            self.nodes.push(Node { pos: pos as u32, next: old_head, check: h });
            (idx, old_head)
        } else {
            let idx = self.node_pos;
            let next = if old_head == (idx + 1) as u32 { self.nodes[idx].next } else { old_head };
            self.nodes[idx] = Node { pos: pos as u32, next, check: h };
            self.node_pos = (idx + 1) % NODES;
            (idx, next)
        };
        let _ = next;
        if old_head == 0 {
            self.filled += 1;
        }
        self.heads[b] = (idx + 1) as u32;
        self.inserts += 1;
    }

    pub fn observe_many(&mut self, toks: &[u32]) {
        for &t in toks {
            self.observe(t);
        }
    }

    pub fn match_len(&self, i: usize) -> u32 {
        self.last_match.get(i).copied().unwrap_or(0)
    }

    fn match_len_at(seq: &[u32], out: &[u32], pos: usize, vlen: usize, n_match: usize) -> u32 {
        let n = n_match.max(1);
        let mut matched = 0usize;
        let limit = n.saturating_sub(1).min(pos).min(vlen);
        for j in 0..limit {
            let vi = vlen - 1 - j;
            let si = pos - 1 - j;
            let vt = if vi < seq.len() { seq[vi] } else { out[vi - seq.len()] };
            if vt == seq[si] {
                matched += 1;
            } else {
                break;
            }
        }
        ((matched + 1).min(n)) as u32
    }

    /// Draft up to `n_max` tokens following `anchor`. `anchor` must be the last
    /// confirmed token; if the pool's own sequence does not end with it, the
    /// anchor is observed first.
    pub fn draft(&mut self, anchor: u32, n_max: usize) -> Vec<u32> {
        self.last_match.clear();
        if !self.cfg.enabled || self.cfg.w <= 0.0 || n_max == 0 {
            return Vec::new();
        }
        if self.off_left > 0 {
            self.off_left -= 1;
            return Vec::new();
        }
        if self.seq.last() != Some(&anchor) {
            self.observe(anchor);
        }
        let key_len = self.cfg.key;
        let max = n_max.min(self.cfg.max);
        if key_len == 0 || max == 0 || self.seq.len() < key_len {
            return Vec::new();
        }
        let mut out: Vec<u32> = Vec::with_capacity(max);
        let mut lens: Vec<u32> = Vec::with_capacity(max);
        for _ in 0..max {
            let slen = self.seq.len();
            let vlen = slen + out.len();
            if vlen < key_len {
                break;
            }
            let mut key: Vec<u32> = Vec::with_capacity(key_len);
            for i in vlen - key_len..vlen {
                key.push(if i < slen { self.seq[i] } else { out[i - slen] });
            }
            let h = hash_key(&key);
            let b = bucket_of(h);
            let mut head = self.heads[b];
            if head == 0 {
                break;
            }
            let mut best: Option<(u32, u32)> = None;
            let mut ambiguity = false;
            let mut steps = 0usize;
            while head != 0 && steps < MAX_CHAIN {
                let idx = (head - 1) as usize;
                if idx >= self.nodes.len() {
                    break;
                }
                let node = self.nodes[idx];
                let next = node.next;
                if node.check == h {
                    let pos = node.pos as usize;
                    if pos < slen && pos >= key_len {
                        let mut exact = true;
                        for j in 0..key_len {
                            if self.seq[pos - key_len + j] != key[j] {
                                exact = false;
                                break;
                            }
                        }
                        if exact {
                            let ml = Self::match_len_at(&self.seq, &out, pos, vlen, self.cfg.n_match);
                            let tok = self.seq[pos];
                            match best {
                                None => best = Some((ml, tok)),
                                Some((bml, btok)) => {
                                    if ml > bml {
                                        best = Some((ml, tok));
                                        ambiguity = false;
                                    } else if ml == bml && tok != btok {
                                        ambiguity = true;
                                    }
                                }
                            }
                        }
                    }
                }
                head = next;
                steps += 1;
            }
            if ambiguity {
                break;
            }
            let Some((ml, tok)) = best else { break };
            if self.stops.contains(&tok) {
                break;
            }
            out.push(tok);
            lens.push(ml);
        }
        self.last_match = lens;
        out
    }

    /// Record one applied ngram slot and whether the verifier accepted it.
    /// EMA below `guard` after >=32 uses parks drafting for 32 verify steps,
    /// then lets it probe again.
    pub fn record(&mut self, accepted: bool) {
        self.used += 1;
        if accepted {
            self.acc += 1;
        }
        let a = if accepted { 1.0 } else { 0.0 };
        if !self.ema_init {
            self.ema = a;
            self.ema_init = true;
        } else {
            self.ema = 0.85 * self.ema + 0.15 * a;
        }
        self.before_guard += 1;
        if self.cfg.guard > 0.0 && self.off_left == 0 && self.before_guard >= 32 && self.ema < self.cfg.guard {
            self.off_left = 32;
            self.before_guard = 0;
        }
    }
}

/// Proposal probability of token `t` under q_mix = (1-w)*q_turbo + w*[t==g].
pub fn mix_prob(q: &[(u32, f32)], ng: Option<u32>, w: f32, t: u32) -> f32 {
    let qt = q.iter().find(|x| x.0 == t).map(|x| x.1).unwrap_or(0.0);
    match ng {
        Some(g) => (1.0 - w) * qt + if t == g { w } else { 0.0 },
        None => qt,
    }
}

/// One rejection-sampling step for a token `d` drawn from q_mix against the
/// target `p`. Returns None when `d` is accepted, otherwise the resampled token
/// from the residual (p - q_mix)_+ (or p when the residual has no mass).
pub fn mix_accept(p: &[(u32, f32)], q: &[(u32, f32)], ng: Option<u32>, w: f32, d: u32, rng: &mut u64) -> Option<u32> {
    let pd = p.iter().find(|x| x.0 == d).map(|x| x.1).unwrap_or(0.0);
    let qd = mix_prob(q, ng, w, d);
    let accept = if qd <= 0.0 { 1.0 } else { (pd / qd).min(1.0) };
    if model::uniform(rng) < accept {
        return None;
    }
    let res: Vec<(u32, f32)> = p.iter().map(|&(t, pt)| (t, (pt - mix_prob(q, ng, w, t)).max(0.0))).collect();
    let z: f32 = res.iter().map(|r| r.1).sum();
    if z > 1e-9 {
        let norm: Vec<(u32, f32)> = res.iter().map(|&(t, v)| (t, v / z)).collect();
        Some(model::draw(&norm, rng))
    } else {
        Some(model::draw(p, rng))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::Fit;

    fn cfg(key: usize, n_match: usize, max: usize) -> Config {
        Config { enabled: true, w: 0.4, key, n_match, max, min_sure: 0.30, guard: 0.35, stats: false }
    }

    #[test]
    fn exact_suffix_chain_and_key_length() {
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4]);
        assert_eq!(p.draft(4, 4), vec![5, 6, 7, 8]);
        assert!(p.match_len(0) >= 5);

        // Same 3-token tail, different 4-gram: key=4 must not match it.
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[10, 2, 3, 4, 77, 1, 2, 3, 4]);
        assert!(p.draft(4, 4).is_empty());

        // Unknown anchor: no draft.
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[1, 2, 3, 4, 5, 6]);
        assert!(p.draft(99, 4).is_empty());

        // key=3 sees the shared tail.
        let mut p = NgramPool::with_config(cfg(3, 12, 4));
        p.observe_many(&[10, 2, 3, 4, 77, 1, 2, 3, 4]);
        let d = p.draft(4, 4);
        assert_eq!(d, vec![77, 1, 2, 3]);
    }

    #[test]
    fn hash_collision_is_skipped_via_next() {
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]);
        let key = [1u32, 2, 3, 4];
        let h = hash_key(&key);
        let b = bucket_of(h);
        let old_head = p.heads[b];
        assert!(old_head != 0);
        // Fake node with the right 64-bit check but a wrong sequence window.
        let idx = p.nodes.len();
        p.nodes.push(Node { pos: 5, next: old_head, check: h });
        p.heads[b] = (idx + 1) as u32;
        assert_eq!(p.draft(4, 4), vec![5, 6, 7, 8]);
    }

    #[test]
    fn stops_repeat_and_agreement() {
        // Stop token cuts the draft before it.
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]);
        p.set_stops(&[6]);
        assert_eq!(p.draft(4, 4), vec![5]);

        // Repeated string: following the shifted suffix walks onto the next
        // occurrence (5,6 then start of the repeat 1,2).
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[5, 6, 7, 8, 9, 10, 1, 2, 3, 4]);
        p.set_stops(&[]);
        assert!(p.draft(4, 4).is_empty());
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 4]);
        assert_eq!(p.draft(4, 4), vec![5, 6, 1, 2]);

        // Two equal-length matches with different continuations: stop.
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[9, 1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 6, 9, 1, 2, 3, 4]);
        p.set_stops(&[]);
        assert!(p.draft(4, 4).is_empty());

        // A strictly longer left match wins over the shorter one.
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[9, 1, 2, 3, 4, 5, 7, 8, 9, 1, 2, 3, 4, 6, 7, 8, 9, 1, 2, 3, 4]);
        p.set_stops(&[]);
        assert_eq!(p.draft(4, 4), vec![6, 7, 8, 9]);
    }

    #[test]
    fn occupancy_guard_thins_inserts() {
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        p.observe_many(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let full = p.inserts;
        assert_eq!(full, 16);

        p.reset();
        p.filled = HEADS * 3 / 5 + 1;
        let before = p.inserts;
        p.observe_many(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        assert_eq!(p.inserts - before, 8);
    }

    #[test]
    fn acceptance_guard_ema() {
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        for _ in 0..31 {
            p.record(false);
        }
        assert_eq!(p.stats().off_left, 0);
        p.record(false);
        assert_eq!(p.stats().off_left, 32);
        // Parked drafts are skipped and counted down.
        for _ in 0..32 {
            assert!(p.draft(1, 4).is_empty());
        }
        assert_eq!(p.stats().off_left, 0);

        // Good acceptance keeps drafting enabled.
        let mut p = NgramPool::with_config(cfg(4, 12, 4));
        for _ in 0..40 {
            p.record(true);
        }
        assert_eq!(p.stats().off_left, 0);
        assert!(p.stats().ema > 0.99);
    }

    #[test]
    fn fit_conf_k_monotonic_and_bounds() {
        let fit = Fit::new();
        let sure = [0.95f32, 0.8, 0.6, 0.4, 0.3, 0.2];
        let mut prev_k = 0usize;
        for most in 1..=sure.len() {
            let k = fit.conf_k(&sure, most, 0.5);
            assert!(k >= 1 && k <= most);
            assert!(k >= prev_k, "conf_k should grow with most");
            prev_k = k;
        }
        let mut prev = usize::MAX;
        for &conf in &[0.01f32, 0.1, 0.3, 0.5, 0.9, 1.1] {
            let k = fit.conf_k(&sure, sure.len(), conf);
            assert!(k <= prev, "conf_k should not grow as conf grows");
            prev = k;
        }
        assert_eq!(fit.conf_k(&sure, 0, 0.5), 0);
        assert_eq!(fit.conf_k(&sure, sure.len(), 0.0), sure.len());
        assert_eq!(fit.conf_k(&sure, sure.len(), 2.0), 1);
    }

    fn distribution_case(p: &[(u32, f32)], q: &[(u32, f32)], ng: Option<u32>, w: f32, rng: &mut u64) -> f32 {
        const N: usize = 100_000;
        let mut counts = [0usize; 16];
        for _ in 0..N {
            let base = model::draw(q, rng);
            let d = match ng {
                Some(g) if model::uniform(rng) < w => g,
                _ => base,
            };
            let out = match mix_accept(p, q, ng, w, d, rng) {
                None => d,
                Some(t) => t,
            };
            if (out as usize) < counts.len() {
                counts[out as usize] += 1;
            }
        }
        let tv: f32 = p
            .iter()
            .map(|&(t, pt)| (counts[t as usize] as f32 / N as f32 - pt).abs())
            .sum::<f32>()
            * 0.5;
        tv
    }

    #[test]
    fn mixed_rejection_distribution_stays_exact() {
        let p: Vec<(u32, f32)> = vec![(0, 0.40), (1, 0.25), (2, 0.15), (3, 0.08), (4, 0.05), (5, 0.03), (6, 0.02), (7, 0.02)];
        let q: Vec<(u32, f32)> = vec![(0, 0.10), (1, 0.15), (2, 0.20), (3, 0.20), (4, 0.15), (5, 0.10), (6, 0.05), (7, 0.05)];
        let mut rng: u64 = 0x1234_5678_9abc_def1;
        // g outside top-k(p) support.
        assert!(distribution_case(&p, &q, Some(99), 0.5, &mut rng) < 0.03);
        // w = 0: pure Turbo proposal path, still exact p.
        assert!(distribution_case(&p, &q, Some(99), 0.0, &mut rng) < 0.03);
        // w = 0.5 with a token of the support.
        assert!(distribution_case(&p, &q, Some(5), 0.5, &mut rng) < 0.03);
        // Different w and g.
        assert!(distribution_case(&p, &q, Some(7), 0.4, &mut rng) < 0.03);
        assert!(distribution_case(&p, &q, None, 0.0, &mut rng) < 0.03);

        // d missing from qs: qd <= 0 must accept with probability 1.
        for seed in 1u64..=16 {
            let mut r = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let one = vec![(0u32, 1.0f32)];
            assert_eq!(mix_accept(&one, &q, None, 0.0, 99, &mut r), None);
            assert_eq!(mix_accept(&one, &q, Some(98), 0.5, 99, &mut r), None);
        }
    }
}
