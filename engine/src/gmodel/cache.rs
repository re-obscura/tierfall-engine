use super::*;

pub(super) fn expert_slot_bytes(exp_sizes: &[[usize; 3]], layer: usize) -> u64 {
    exp_sizes
        .get(layer)
        .map(|s| (s.iter().sum::<usize>() as u64 + 255) & !255)
        .unwrap_or(1)
        .max(1)
}

/// LCNU probability estimate for one (layer, expert): EMA of "routed on this
/// layer visit" blended with smoothed visit frequency and prior nu/ne
/// (α=0.3, β=0.5, prior weight 4).
pub(super) fn lcnu_prob(ema: f32, freq: f32, visits: f32, prior: f32) -> f32 {
    0.5 * ema + 0.5 * (freq + 4.0 * prior) / (visits + 4.0)
}

/// One layer visit observation from the distinct routed experts (once per
/// expert per visit, not per token). Updates every expert's EMA and frequency.
pub(super) fn lcnu_observe<I: IntoIterator<Item = usize>>(
    ema: &mut [f32],
    freq: &mut [f32],
    visits: &mut [f32],
    once: &mut [bool],
    l: usize,
    ne: usize,
    routed: I,
) {
    if ema.is_empty() || l >= visits.len() || once.len() < ne {
        return;
    }
    visits[l] += 1.0;
    for b in once.iter_mut() {
        *b = false;
    }
    for e in routed {
        if e < ne {
            once[e] = true;
        }
    }
    let base = l * ne;
    for e in 0..ne {
        let k = base + e;
        let hit = once[e];
        ema[k] = 0.7 * ema[k] + if hit { 0.3 } else { 0.0 };
        if hit {
            freq[k] += 1.0;
        }
    }
}

/// Seed LCNU state from saved usage counts so warm-start ranks match prior heat.
pub(super) fn lcnu_seed(v: &[f32], ema: &mut [f32], freq: &mut [f32], visits: &mut [f32], nl: usize, ne: usize) {
    if v.len() < nl * ne || ema.len() < nl * ne || freq.len() < nl * ne || visits.len() < nl {
        return;
    }
    for l in 0..nl {
        let sum: f32 = v[l * ne..(l + 1) * ne].iter().sum();
        visits[l] = sum.max(1.0);
        for e in 0..ne {
            let k = l * ne + e;
            freq[k] = v[k];
            ema[k] = if sum > 0.0 { (v[k] / sum).clamp(0.0, 1.0) } else { 0.0 };
        }
    }
}

/// Expected hits per MiB of VRAM: a popular expert in a large slot must not
/// crowd out a cheaper expert with a higher hit density (GSQ-RCO mixed sizes).
pub(super) fn expert_density_w<W: Fn(usize) -> f32>(w: &W, exp_sizes: &[[usize; 3]], ne: usize, key: usize) -> f32 {
    let mib = expert_slot_bytes(exp_sizes, key / ne) as f32 / ((1u64 << 20) as f32);
    w(key) / mib
}

#[cfg(test)]
pub(super) fn expert_density(counts: &[f32], exp_sizes: &[[usize; 3]], ne: usize, key: usize) -> f32 {
    expert_density_w(&|k| counts[k], exp_sizes, ne, key)
}

/// Candidates for `warm_step` ordered by hits/MiB; picks respect slot class,
/// `ahead` keeps the prefetch order for the remaining dense candidates.
pub(super) fn warm_picks_w<W: Fn(usize) -> f32>(
    w: &W,
    exp_sizes: &[[usize; 3]],
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    mut free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut cand: Vec<usize> = (0..dense.len() * ne).filter(|k| !slot_of.contains_key(k) && !dense[k / ne]).collect();
    cand.sort_by(|a, b| {
        expert_density_w(w, exp_sizes, ne, *b)
            .total_cmp(&expert_density_w(w, exp_sizes, ne, *a))
            .then((a % ne).cmp(&(b % ne)))
            .then(a.cmp(b))
    });
    let mut picks = Vec::new();
    let mut ahead = Vec::new();
    for key in cand {
        if picks.len() < max && !free.iter().all(|f| f.is_empty()) {
            if let Some(slot) = free[layer_class[key / ne]].pop() {
                picks.push((key, slot));
                continue;
            }
        }
        if ahead.len() >= max {
            break;
        }
        ahead.push(key);
    }
    (picks, ahead)
}

#[cfg(test)]
pub(super) fn warm_picks(
    counts: &[f32],
    exp_sizes: &[[usize; 3]],
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    warm_picks_w(&|k| counts[k], exp_sizes, ne, dense, layer_class, slot_of, max, free)
}

/// Resident expert slot with the lowest hits/MiB among slots accepted by `eligible`.
pub(super) fn density_victim_w<W: Fn(usize) -> f32, F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    w: &W,
    exp_sizes: &[[usize; 3]],
    ne: usize,
    eligible: F,
) -> Option<(usize, f32)> {
    owner
        .iter()
        .enumerate()
        .filter(|(s, o)| match o {
            Some(k) if *k != KV_OWN => eligible(*s, *k),
            _ => false,
        })
        .map(|(s, o)| (s, expert_density_w(w, exp_sizes, ne, o.unwrap())))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
}

pub(super) fn density_victim<F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    counts: &[f32],
    exp_sizes: &[[usize; 3]],
    ne: usize,
    eligible: F,
) -> Option<(usize, f32)> {
    density_victim_w(owner, &|k| counts[k], exp_sizes, ne, eligible)
}

/// Hits/MiB of `key` over the physical bytes of the slot it occupies.
pub(super) fn slot_density_w<W: Fn(usize) -> f32>(w: &W, key: usize, slot_bytes: u64) -> f32 {
    w(key) / (slot_bytes.max(1) as f32 / ((1u64 << 20) as f32))
}

/// Resident slot with the lowest hits/MiB counted against its physical slot bytes.
pub(super) fn density_victim_nested_w<W: Fn(usize) -> f32, F: Fn(usize, usize) -> bool>(
    owner: &[Option<usize>],
    w: &W,
    slot_class: &[usize],
    class_size: &[u64],
    eligible: F,
) -> Option<(usize, f32)> {
    owner
        .iter()
        .enumerate()
        .filter(|(s, o)| match o {
            Some(k) if *k != KV_OWN => eligible(*s, *k),
            _ => false,
        })
        .map(|(s, o)| (s, slot_density_w(w, o.unwrap(), class_size[slot_class[s]])))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
}

/// Nested-class warm picks: a free slot of class `c` can host any candidate with
/// `layer_class <= c`. Slots are filled from smallest class upward with the
/// highest-weight fitting candidate (density over the occupied slot's bytes),
/// so small slots stay reserved for small experts.
pub(super) fn warm_picks_nested_w<W: Fn(usize) -> f32>(
    w: &W,
    ne: usize,
    dense: &[bool],
    layer_class: &[usize],
    slot_of: &HashMap<usize, usize>,
    max: usize,
    free: Vec<Vec<usize>>,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut cand: Vec<usize> = (0..dense.len() * ne).filter(|k| !slot_of.contains_key(k) && !dense[k / ne]).collect();
    cand.sort_by(|a, b| w(*b).total_cmp(&w(*a)).then(a.cmp(b)));
    let mut used = vec![false; cand.len()];
    let mut picks = Vec::new();
    for (c, mut slots) in free.into_iter().enumerate() {
        if picks.len() >= max {
            break;
        }
        while let Some(s) = slots.pop() {
            if picks.len() >= max {
                break;
            }
            let Some(i) = cand.iter().enumerate().position(|(i, &k)| !used[i] && layer_class[k / ne] <= c) else { break };
            used[i] = true;
            picks.push((cand[i], s));
        }
    }
    let mut ahead = Vec::new();
    for (i, &k) in cand.iter().enumerate() {
        if !used[i] {
            if ahead.len() >= max {
                break;
            }
            ahead.push(k);
        }
    }
    (picks, ahead)
}


impl GpuModel {
    pub(super) fn set_slot(&mut self, key: usize, slot: Option<usize>) {
        match slot {
            Some(s) => {
                self.slot_of.insert(key, s);
            }
            None => {
                self.slot_of.remove(&key);
            }
        }
        if let Some(z) = self.zs.as_mut() {
            z.host_slot[key] = slot.map(|s| s as u32).unwrap_or(u32::MAX);
            z.dirty = true;
        }
    }

    pub fn cached_experts(&self) -> (usize, usize) {
        (self.slot_of.len(), self.slots.len())
    }

    pub fn usage(&self) -> (usize, usize, Vec<f32>) {
        let v = if self.life.iter().any(|x| *x > 0.0) { &self.life } else { &self.counts };
        (self.cpu.cfg.n_layer, self.dm.ne, v.clone())
    }

    pub fn settle_begin(&mut self) -> bool {
        let (a, b): (f32, f32) = (self.life.iter().sum(), self.counts.iter().sum());
        if a <= 0.0 || !self.exp_ok || self.slots.is_empty() {
            return false;
        }
        let mass = (200 * self.dm.nu * self.cpu.cfg.n_layer) as f32;
        let (wa, wb) = if b > 0.0 { (0.75 * mass / a, 0.25 * mass / b) } else { (mass / a, 0.0) };
        for (c, l) in self.counts.iter_mut().zip(&self.life) {
            *c = wa * l + wb * *c;
        }
        true
    }

    pub fn settle_step(&mut self, max: usize) -> Result<usize, String> {
        let n = self.trade(max, max, 1.1, 0.25, 0.25)?;
        self.g.flush_stage()?;
        Ok(n)
    }

    /// Residency priority key: raw counts when off, LCNU probability * scale when on.
    pub(super) fn weight(&self, key: usize) -> f32 {
        if self.lcnu {
            let ne = self.dm.ne;
            let prior = self.dm.nu as f32 / ne as f32;
            lcnu_prob(self.lcnu_ema[key], self.lcnu_freq[key], self.lcnu_visits[key / ne], prior) * self.lcnu_scale
        } else {
            self.counts[key]
        }
    }

    pub(super) fn weights(&self) -> Vec<f32> {
        if self.lcnu {
            let ne = self.dm.ne;
            let prior = self.dm.nu as f32 / ne as f32;
            (0..self.counts.len())
                .map(|k| lcnu_prob(self.lcnu_ema[k], self.lcnu_freq[k], self.lcnu_visits[k / ne], prior) * self.lcnu_scale)
                .collect()
        } else {
            self.counts.clone()
        }
    }

    pub(super) fn lcnu_visit<I: IntoIterator<Item = usize>>(&mut self, l: usize, routed: I) {
        if !self.lcnu {
            return;
        }
        let ne = self.dm.ne;
        let GpuModel { lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, .. } = self;
        lcnu_observe(lcnu_ema, lcnu_freq, lcnu_visits, lcnu_once, l, ne, routed);
    }

    pub fn set_usage(&mut self, v: &[f32]) {
        if v.len() == self.counts.len() {
            self.counts.copy_from_slice(v);
            self.life.copy_from_slice(v);
            if self.lcnu {
                let (nl, ne) = (self.lcnu_visits.len(), self.dm.ne);
                lcnu_seed(v, &mut self.lcnu_ema, &mut self.lcnu_freq, &mut self.lcnu_visits, nl, ne);
            }
        }
    }

    pub fn warm_step(&mut self, max: usize) -> Result<usize, String> {
        if !self.exp_ok || self.slot_of.len() >= self.exp_cap {
            return Ok(0);
        }
        let max = max.min(self.exp_cap - self.slot_of.len());
        let mut free: Vec<Vec<usize>> = vec![Vec::new(); self.slot_class.iter().max().map(|m| m + 1).unwrap_or(0)];
        for (s, o) in self.owner.iter().enumerate().rev() {
            if o.is_none() {
                free[self.slot_class[s]].push(s);
            }
        }
        if free.iter().all(|f| f.is_empty()) {
            return Ok(0);
        }
        let ne = self.dm.ne;
        let (picks, ahead) = if nested_on() {
            warm_picks_nested_w(&|k| self.weight(k), ne, &self.dense, &self.layer_class, &self.slot_of, max, free)
        } else {
            warm_picks_w(&|k| self.weight(k), &self.exp_sizes, ne, &self.dense, &self.layer_class, &self.slot_of, max, free)
        };
        let cpu = Arc::clone(&self.cpu);
        let bytes: Vec<&[u8]> = picks.iter().map(|p| p.0).chain(ahead.iter().copied()).flat_map(|k| cpu.expert_bytes(k / ne, k % ne)).collect();
        crate::os::prefetch(&bytes);
        if cfg!(target_os = "macos") {
            let moves: Vec<(vk::Buffer, u64, Vec<&[u8]>)> = picks.iter().map(|&(key, slot)| (self.slots[slot].1, self.slots[slot].2, cpu.expert_bytes(key / ne, key % ne).to_vec())).collect();
            self.g.stage_all(&moves)?;
        }
        for &(key, slot) in &picks {
            let parts = cpu.expert_bytes(key / ne, key % ne);
            let (_, buf, off) = self.slots[slot];
            if !cfg!(target_os = "macos") {
                self.g.stage(buf, off, &parts)?;
            }
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
        }
        self.g.flush_stage()?;
        for &(key, _) in &picks {
            crate::os::release(&cpu.expert_bytes(key / ne, key % ne));
        }
        Ok(picks.len())
    }

    /// Reset per-request timing counters (called between prefill and decode).
    pub fn reset_timers(&mut self) {
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
    }

    pub fn take_stats(&mut self, tokens: usize) -> String {
        let n = tokens.max(1) as f64;
        let s = format!(
            "forward {:.1} ms (submit {:.1} · fence {:.1} · GPU wait {:.1} · CPU experts {:.1} [{} slow calls, {:.0} ms] · host {:.1} · other {:.1}) · cache upkeep {:.1} ms per token · cache {}/{} · hit rate {:.0}% ({} hits, {} misses, {} streamed) · {} swaps · {} redone · {} answers late · {:.0}% of experts shared between words",
            self.t_fwd * 1000.0 / n,
            self.g.t_submit * 1000.0 / n,
            self.g.t_fence * 1000.0 / n,
            self.t_gpu * 1000.0 / n,
            self.t_experts * 1000.0 / n,
            self.slow_calls,
            self.t_slow * 1000.0,
            self.t_host * 1000.0 / n,
            (self.t_fwd - self.t_gpu - self.t_experts - self.t_host) * 1000.0 / n,
            self.t_maint * 1000.0 / n,
            self.slot_of.len(),
            self.slots.len(),
            100.0 * self.hits as f64 / (self.hits + self.misses).max(1) as f64,
            self.hits,
            self.misses,
            self.streamed,
            self.swaps,
            self.zs.as_ref().map(|z| z.redo).unwrap_or(0),
            self.n_late,
            100.0 - 100.0 * self.n_uniq as f64 / self.n_pick.max(1) as f64
        );
        let mut s = s;
        if self.moe_stats {
            use std::sync::atomic::Ordering::Relaxed;
            let c = DBG_CALLS.swap(0, Relaxed);
            let it = DBG_ITEMS.swap(0, Relaxed);
            let pr = DBG_PAIRS.swap(0, Relaxed);
            let on = DBG_ONE.swap(0, Relaxed);
            s.push_str(&format!(" · moe_batch {} calls, {} items ({:.1}/call), {} pairs ({:.1}/item), {} pc1", c, it, it as f64 / c.max(1) as f64, pr, pr as f64 / it.max(1) as f64, on));
            let mut h = String::new();
            for k in 0..8 {
                let a = DBG_B[k].swap(0, Relaxed);
                let b = DBG_BP[k].swap(0, Relaxed);
                if a > 0 { h.push_str(&format!(" [{}-{}]:{}i/{}p", k * 8 + 1, k * 8 + 8, a, b)); }
            }
            s.push_str(&format!(" · pc{}", h));
        }
        self.n_late = 0;
        self.n_pick = 0;
        self.n_uniq = 0;
        self.t_gpu = 0.0;
        self.t_experts = 0.0;
        self.t_host = 0.0;
        self.t_fwd = 0.0;
        self.t_maint = 0.0;
        self.slow_calls = 0;
        self.t_slow = 0.0;
        self.g.t_submit = 0.0;
        self.g.t_fence = 0.0;
        self.hits = 0;
        self.misses = 0;
        self.streamed = 0;
        self.swaps = 0;
        s
    }

    pub fn maintain_n(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let t0 = Instant::now();
        let r = self.maintain_inner(n_tok, max_swaps);
        self.t_maint += t0.elapsed().as_secs_f64();
        r
    }

    pub(super) fn maintain_inner(&mut self, n_tok: usize, max_swaps: usize) -> Result<(), String> {
        let decay = decay_value().powi(n_tok as i32);
        for c in self.counts.iter_mut() {
            *c *= decay;
        }
        // LCNU (ema, freq, visits) is cumulative; recency comes from the EMA on each layer visit.
        if self.writing {
            let slow = 0.9995f32.powi(n_tok as i32);
            for c in self.life.iter_mut() {
                *c *= slow;
            }
        }
        if self.slots.is_empty() || max_swaps == 0 || !self.exp_ok {
            return Ok(());
        }
        let most = if self.writing { self.swap_most.max(max_swaps) } else { max_swaps };
        self.trade(max_swaps, most, 1.5, 0.5, 4.0)?;
        if self.writing {
            self.g.barrier();
            return Ok(());
        }
        self.g.flush_stage()
    }

    pub(super) fn trade(&mut self, sure: usize, most: usize, times: f32, plus: f32, extra: f32) -> Result<usize, String> {
        let ne = self.dm.ne;
        let weights = self.weights();
        let w = |k| weights[k];
        let nested = nested_on();
        let mut cand: Vec<(f32, usize)> = (0..self.counts.len())
            .filter(|k| w(*k) > 0.5 && !self.slot_of.contains_key(k))
            .map(|k| (if nested { w(k) } else { expert_density_w(&w, &self.exp_sizes, ne, k) }, k))
            .collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        cand.truncate(most);
        let mut free: Vec<Vec<usize>> = Vec::new();
        if nested {
            free = vec![Vec::new(); self.class_size.len()];
            for (s, o) in self.owner.iter().enumerate().rev() {
                if o.is_none() {
                    free[self.slot_class[s]].push(s);
                }
            }
        }
        let cpu = Arc::clone(&self.cpu);
        let mut moves: Vec<(vk::Buffer, u64, Vec<&[u8]>)> = Vec::new();
        for (i, (cnt, key)) in cand.into_iter().enumerate() {
            let kc = self.layer_class[key / ne];
            let mib = expert_slot_bytes(&self.exp_sizes, key / ne) as f32 / ((1u64 << 20) as f32);
            let room = self.slot_of.len() < self.exp_cap;
            let slot = if nested {
                match (kc..free.len()).find(|&c| room && !free[c].is_empty()) {
                    Some(c) => {
                        let s = free[c].pop().unwrap();
                        Some(s)
                    }
                    None => {
                        let Some((vs, vc)) = density_victim_nested_w(&self.owner, &w, &self.slot_class, &self.class_size, |s, _| self.slot_class[s] >= kc) else {
                            continue;
                        };
                        let bytes = self.class_size[self.slot_class[vs]];
                        let slot_mib = bytes as f32 / ((1u64 << 20) as f32);
                        // Both densities use the victim's occupied slot bytes, so the
                        // hysteresis margin stays in weight units (counts when off).
                        if vc * times + (if i < sure { plus } else { extra }) / slot_mib >= slot_density_w(&w, key, bytes) {
                            continue;
                        }
                        let old = self.owner[vs].take().unwrap();
                        self.set_slot(old, None);
                        Some(vs)
                    }
                }
            } else {
                match (0..self.owner.len()).find(|&s| room && self.owner[s].is_none() && self.slot_class[s] == kc) {
                    Some(s) => Some(s),
                    None => {
                        let Some((vs, vc)) = density_victim_w(&self.owner, &w, &self.exp_sizes, ne, |s, _| self.slot_class[s] == kc) else {
                            continue;
                        };
                        // Victim and candidate share class kc, so multiplying by mib
                        // keeps the hysteresis margin in weight units (counts when off).
                        if vc * times + (if i < sure { plus } else { extra }) / mib >= cnt {
                            continue;
                        }
                        let old = self.owner[vs].take().unwrap();
                        self.set_slot(old, None);
                        Some(vs)
                    }
                }
            };
            let Some(slot) = slot else { continue; };
            let (_, buf, off) = self.slots[slot];
            moves.push((buf, off, cpu.expert_bytes(key / ne, key % ne).to_vec()));
            self.owner[slot] = Some(key);
            self.set_slot(key, Some(slot));
            self.swaps += 1;
        }
        self.g.stage_all(&moves)?;
        Ok(moves.len())
    }


    pub fn start_warm(&mut self, wait: bool) {
        self.start_warm_after(wait, 0, false);
    }

    pub fn start_warm_reported(&mut self) {
        self.start_warm_after(false, 0, true);
    }

    pub fn start_warm_after(&mut self, wait: bool, delay_secs: u64, report: bool) {
        if std::env::var("LMX_NOWARM").is_ok() {
            if report {
                warm_report_end();
            }
            return;
        }
        let cpu = Arc::clone(&self.cpu);
        let (nl, ne) = (cpu.cfg.n_layer, cpu.cfg.n_expert);
        let mut order: Vec<(f32, usize)> = (0..nl * ne).filter(|k| !self.slot_of.contains_key(k) && !self.dense[k / ne]).map(|k| (self.counts[k], k)).collect();
        if self.mtp && ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().all(|suf| cpu.weights().any(|(n, _)| *n == format!("blk.{nl}.{suf}"))) {
            for e in 0..ne {
                order.push((0.0, nl * ne + e));
            }
        }
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let order: Arc<Vec<usize>> = Arc::new(order.into_iter().map(|o| o.1).collect());
        if report {
            warm_report_begin(order.len());
        }
        self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        let total = crate::os::memory_status().map(|m| m.total).unwrap_or(0);
        let reserve = if cfg!(target_os = "linux") { (total / 6).max(3 << 30) } else { (total / 4).max(4 << 30) };
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers = std::env::var("LMX_WARMT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (cpu, order, next, stop) = (Arc::clone(&cpu), Arc::clone(&order), Arc::clone(&next), Arc::clone(&self.warm_stop));
                std::thread::spawn(move || {
                    crate::os::background_priority();
                    let t0 = Instant::now();
                    while t0.elapsed().as_secs() < delay_secs {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= order.len() || stop.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        if i % 16 == 0 && crate::os::memory_status().map(|m| m.avail < reserve).unwrap_or(true) {
                            stop.store(true, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        let k = order[i];
                        std::hint::black_box(crate::os::warm(&cpu.expert_bytes(k / ne, k % ne)));
                        if report {
                            WARM_DONE.fetch_max(i + 1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if w == 0 {
                        let got = next.load(std::sync::atomic::Ordering::Relaxed).min(order.len());
                        if report {
                            WARM_DONE.store(got, std::sync::atomic::Ordering::Relaxed);
                            warm_report_end();
                        }
                        crate::ipc::log("info", format!("ram warm-up stopped at {} of {} experts after {:.1}s", got, order.len(), t0.elapsed().as_secs_f64()));
                    }
                })
            })
            .collect();
        if wait {
            for h in handles {
                let _ = h.join();
            }
            if std::env::var("LMX_WARMLOG").is_ok() {
                eprintln!("warmed {} experts in {:.1}s", next.load(std::sync::atomic::Ordering::Relaxed).min(order.len()), t0.elapsed().as_secs_f64());
            }
            self.warm_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
pub(super) static WARM_DONE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static WARM_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static WARM_GEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static WARM_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn warm_msg(done: usize, total: usize, finished: bool) -> crate::json::Json {
    crate::json::Json::obj().set("type", "warm_progress").set("done", done).set("total", total).set("finished", finished)
}

pub fn warm_report_at(done: usize) {
    WARM_DONE.fetch_max(done, std::sync::atomic::Ordering::Relaxed);
}

pub fn warm_report_begin(total: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    WARM_DONE.store(0, Relaxed);
    WARM_TOTAL.store(total, Relaxed);
    WARM_ON.store(true, Relaxed);
    let gen = WARM_GEN.fetch_add(1, Relaxed) + 1;
    std::thread::spawn(move || loop {
        if WARM_GEN.load(Relaxed) != gen {
            return;
        }
        let on = WARM_ON.load(Relaxed);
        crate::ipc::send(&warm_msg(WARM_DONE.load(Relaxed), WARM_TOTAL.load(Relaxed), !on));
        if !on {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1000));
    });
}

pub fn warm_report_end() {
    WARM_ON.store(false, std::sync::atomic::Ordering::Relaxed);
}

